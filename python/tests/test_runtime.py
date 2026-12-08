"""Hardware-free binding/runtime tests. No test activates GPIO."""
from array import array
import gc
import importlib.util
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import hub75gpu as h


def display(width=16, height=16, **kwargs):
    return h.Display(h.DisplayConfig(width=width, height=height, offscreen=True, **kwargs))


class LifecycleTests(unittest.TestCase):
    def test_timeout_cleanup_does_not_take_blocking_stats_lock(self):
        d = display()
        runtime = d._runtime
        class Pending:
            def close(self, timeout):
                raise TimeoutError("simulated uninterruptible worker")
            def state(self):
                return h.DisplayState.STOPPING
            def stats(self):
                raise AssertionError("close timeout must not reacquire a busy render mutex")
        d._runtime = Pending()
        try:
            with self.assertRaises(TimeoutError):
                d.close(0)
            self.assertFalse(d.closed)
            self.assertEqual(d.state, h.DisplayState.STOPPING)
        finally:
            d._runtime = runtime
            d.close()

    def test_stop_request_is_observable_before_join(self):
        d = display()
        d.request_stop()
        self.assertEqual(d.state, h.DisplayState.STOPPING)
        d.wait(0)
        self.assertEqual(d.state, h.DisplayState.STOPPED)
        d.close()
        self.assertEqual(d.state, h.DisplayState.CLOSED)

    def test_wait_before_start_and_immutable_config(self):
        d = display()
        d.wait(0)
        self.assertEqual(d.state, h.DisplayState.CREATED)
        with self.assertRaises(AttributeError):
            d.config = h.DisplayConfig()
        d.start().close()
        self.assertEqual(d.state, h.DisplayState.CLOSED)

    def test_import_does_not_replace_signals(self):
        original = signal.getsignal(signal.SIGINT)
        import importlib
        importlib.reload(h)
        self.assertIs(signal.getsignal(signal.SIGINT), original)

    def test_never_started_close(self):
        d = display()
        d.close()
        d.close()
        self.assertTrue(d.closed)
        with self.assertRaises(h.StateError):
            d.start()

    def test_stop_before_first_frame(self):
        d = display().start()
        d.request_stop()
        d.wait(1)
        d.close(1)

    def test_start_one_shot(self):
        with display() as d:
            with self.assertRaises(h.StateError):
                d.start()
        with self.assertRaises(h.StateError):
            d.snapshot()

    def test_cancel_and_submit(self):
        with display() as d:
            with self.assertRaisesRegex(RuntimeError, "application"):
                with d.frame() as f:
                    f.clear((255, 0, 0))
                    raise RuntimeError("application")
            self.assertEqual(d.stats()["submitted"], 0)
            with d.frame() as f:
                f.clear((1, 2, 3))
            self.assertEqual(d.snapshot(), bytes((1, 2, 3, 255)) * 256)
            self.assertEqual(d.stats()["submitted"], 1)
            with self.assertRaises(h.StateError):
                f.clear()
            with self.assertRaises(h.StateError):
                f.__enter__()

    def test_nested_frame_and_double_finish(self):
        with display() as d:
            with d.frame() as frame:
                with self.assertRaises(h.BusyError):
                    with d.frame():
                        pass
                frame.submit()
                with self.assertRaises(h.StateError):
                    frame.submit()

    def test_wrong_thread(self):
        failures = []
        with display() as d:
            with d.frame() as frame:
                def wrong():
                    for op in (lambda: frame.clear(), lambda: d._runtime.submit(),
                               lambda: d._runtime.cancel()):
                        try:
                            op()
                        except h.StateError:
                            failures.append(True)
                t = threading.Thread(target=wrong)
                t.start()
                t.join(2)
                self.assertFalse(t.is_alive())
        self.assertEqual(len(failures), 3)

    def test_close_revokes_frame(self):
        d = display().start()
        frame = d.frame().__enter__()
        d.close(1)
        with self.assertRaises(h.StateError):
            frame.submit()
        frame.__exit__(RuntimeError, RuntimeError(), None)

    def test_concurrent_close_and_native_wait(self):
        d = display().start()
        errors = []
        def wait():
            try:
                d.wait(2)
            except Exception as exc:
                errors.append(exc)
        t = threading.Thread(target=wait)
        t.start()
        time.sleep(0.01)
        d.close(2)
        t.join(3)
        self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])

    def test_sequential_sessions_and_descriptors(self):
        gc.collect()
        before = len(os.listdir("/proc/self/fd"))
        threads = len(os.listdir("/proc/self/task"))
        for size in (8, 64, 32, 128, 16) * 6:
            with display(size, size) as d:
                with d.frame() as frame:
                    frame.clear((size, 22, 33))
                self.assertEqual(d.snapshot()[:4], bytes((size, 22, 33, 255)))
        gc.collect()
        self.assertEqual(len(os.listdir("/proc/self/fd")), before)
        self.assertEqual(len(os.listdir("/proc/self/task")), threads)

    def test_frame_gc_cancels(self):
        with display() as d:
            frame = d.frame().__enter__()
            del frame
            gc.collect()
            with d.frame() as f:
                f.clear()


class ValidationTests(unittest.TestCase):
    def test_output_defaults_and_weighted_offscreen(self):
        c = h.DisplayConfig()
        self.assertEqual(c.output_mode, h.OutputMode.EQUAL_SLOT)
        self.assertEqual((c.bit_depth, c.pwm_bits, c.pwm_lsb_ns), (64, 11, 130))
        self.assertEqual((c.frame_pause_us, c.rt_sched, c.pio_oe, c.video_record, c.auto_trim_dark),
                         (0, True, False, False, False))
        self.assertEqual(c.color_curve, h.ColorCurve.CIE)
        for bits in (1, 11):
            for curve in h.ColorCurve:
                with self.subTest(bits=bits, curve=curve):
                    with h.Display(h.DisplayConfig(width=16, height=16, offscreen=True,
                                   output_mode=h.OutputMode.WEIGHTED_BCM,
                                   pwm_bits=bits, color_curve=curve, queue_depth=1)) as d:
                        with d.frame() as f:
                            f.clear((3, 17, 91))
                        self.assertEqual(d.snapshot(), bytes((3, 17, 91, 255)) * 256)
                        stats = d.stats()
                        self.assertEqual(stats["mapped"], 0)
                        self.assertEqual(stats["scanned"], 0)
                        self.assertEqual(stats["active_pwm_bits"], bits)
        # auto_trim_dark is rejected on equal-slot and trims active_pwm_bits on weighted modes.
        with self.assertRaises(ValueError):
            h.Display(h.DisplayConfig(offscreen=True, output_mode=h.OutputMode.EQUAL_SLOT,
                                      auto_trim_dark=True))
        with h.Display(h.DisplayConfig(width=192, height=192, panel_width=64, panel_height=64,
                                       ports=3, chains=3, offscreen=True,
                                       output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
                                       pwm_bits=11, pwm_lsb_ns=130, brightness=64,
                                       auto_trim_dark=True)) as d:
            stats = d.stats()
            self.assertEqual(stats["active_pwm_bits"], 8)
            self.assertEqual(stats["pio_dma_xfers"], 0)
            self.assertEqual(stats["pio_dma_underruns"], 0)

    def test_weighted_physical_queue_requires_successor_slot(self):
        # Constructor validation only; never opens GPIO or starts a scanner.
        with self.assertRaises(ValueError):
            h.Display(h.DisplayConfig(output_mode=h.OutputMode.WEIGHTED_BCM, queue_depth=1))

    def test_removed_gpio_cpu_is_unknown(self):
        for value in (-1, 0, 3):
            with self.assertRaisesRegex(TypeError, "gpio_cpu"):
                h.DisplayConfig(gpio_cpu=value)
            with self.assertRaisesRegex(TypeError, "unknown configuration option: gpio_cpu"):
                h._native.Runtime(dict(offscreen=True, gpio_cpu=value))

    def test_config_ranges(self):
        cases = [dict(width=0), dict(height=-1), dict(width=2**64), dict(width=4097),
                 dict(bit_depth=8), dict(bit_depth=31), dict(bit_depth=65), dict(fps=0),
                 dict(brightness=255), dict(queue_depth=3), dict(ports=4), dict(chains=17),
                 dict(panel_order=8), dict(gamma=float("nan")), dict(dither=float("inf")),
                 dict(offscreen=1), dict(mapping=99),
                 dict(output_mode=3), dict(color_curve=2), dict(pwm_bits=0),
                 dict(pwm_bits=12), dict(pwm_lsb_ns=0), dict(pwm_lsb_ns=-1),
                 dict(pwm_lsb_ns=2**32), dict(pwm_lsb_ns=1.5),
                 dict(frame_pause_us=50001), dict(frame_pause_us=-1), dict(rt_sched=1), dict(pio_oe=1),
                 dict(video_record=1), dict(auto_trim_dark=1)]
        for case in cases:
            with self.subTest(case=case):
                values = dict(offscreen=True)
                values.update(case)
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    h.Display(h.DisplayConfig(**values))

    def test_invalid_physical_topology_before_activation(self):
        with self.assertRaises(ValueError):
            h.Display(h.DisplayConfig(width=65))

    def test_validate_config_without_runtime_allocation(self):
        h.DisplayConfig(width=16, height=16, offscreen=True).validate()
        h.validate_config(h.DisplayConfig(width=128, height=128, panel_width=64, panel_height=64,
                                          ports=2, chains=2, offscreen=False))
        with self.assertRaises(ValueError):
            h.DisplayConfig(width=65, offscreen=False).validate()
        with self.assertRaises(ValueError):
            h.validate_config(h.DisplayConfig(offscreen=True, output_mode=h.OutputMode.EQUAL_SLOT,
                                              auto_trim_dark=True))
        with self.assertRaises(TypeError):
            h.validate_config({"offscreen": True})

    def test_public_exports_and_image_properties(self):
        for symbol in ("OutputMode", "ColorCurve", "validate_config"):
            self.assertIn(symbol, h.__all__)
        im = h.Image(4, 3)
        self.assertEqual((im.width, im.height, im.dimensions), (4, 3, (4, 3)))
        with im.view() as view:
            self.assertEqual(len(view), 4 * 3 * 4)
        im.close()

    def test_interruption_after_acquire_returns_lease(self):
        with display() as d:
            original = h._wait
            def interrupted(call, timeout):
                original(call, timeout)
                raise KeyboardInterrupt
            h._wait = interrupted
            try:
                with self.assertRaises(KeyboardInterrupt):
                    d.frame().__enter__()
            finally:
                h._wait = original
            with d.frame(0) as frame:
                frame.clear((7, 8, 9))
            self.assertEqual(d.snapshot(), bytes((7, 8, 9, 255)) * (16 * 16))

    def test_bad_timeout(self):
        with display() as d:
            for timeout in (-1, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    d.frame(timeout)

    def test_bad_colors_coords_polygons(self):
        with display() as d:
            with d.frame() as f:
                for color in ((256, 0, 0), (-1, 0, 0), (1.5, 0, 0), (1, 2), (2**100, 0, 0)):
                    with self.subTest(color=color), self.assertRaises((ValueError, TypeError, OverflowError)):
                        f.clear(color)
                for xy in ((-1, 1), (65536, 0), (16, 0), (math.nan, 0), (1.5, 0)):
                    with self.assertRaises((ValueError, TypeError, OverflowError)):
                        f.pixel(*xy, (255, 0, 0))
                for points in ([(0, 0)] * 2, [(0, 0)] * 33, [(0, 0), (math.nan, 1), (1, 0)]):
                    with self.assertRaises(ValueError):
                        f.polygon(points, (255, 0, 0))

    def test_wrong_resources_and_properties(self):
        with self.assertRaises((TypeError, ValueError)):
            h.Scene3D().add(h.Camera())
        t = h.Transform()
        for value in ((0, 1, 1), (math.nan, 1, 1), (1, 1), (1e100, 1, 1), (1e-30, 1, 1), (1e5, 1, 1)):
            with self.assertRaises(ValueError):
                t.scale = value
        t.close()
        with self.assertRaises(h.StateError):
            t.position = (0, 0, 0)


class ImageTests(unittest.TestCase):
    def test_rgba_round_trip(self):
        pixels = bytes((i % 256 for i in range(16 * 16 * 4)))
        # Force opaque alpha so source-over is a byte-identical upload.
        pixels = bytearray(pixels)
        pixels[3::4] = bytes([255]) * 256
        im = h.Image(16, 16, pixels)
        self.assertEqual(im.tobytes(), pixels)
        with display() as d:
            with d.frame() as f:
                f.blit(im)
            self.assertEqual(d.snapshot(), pixels)

    def test_native_image_transforms(self):
        raw = bytes((1, 0, 0, 255, 2, 0, 0, 255, 3, 0, 0, 255, 4, 0, 0, 255))
        image = h.Image(2, 2, raw)
        self.assertEqual(image.transformed(h.Mapping.NONE).tobytes(), raw)
        self.assertEqual(image.transformed(h.Mapping.FLIP).tobytes()[::4], bytes((3, 4, 1, 2)))
        self.assertEqual(image.transformed(h.Mapping.MIRROR).tobytes()[::4], bytes((2, 1, 4, 3)))
        self.assertEqual(image.transformed(h.Mapping.MIRROR_FLIP).tobytes()[::4], bytes((4, 3, 2, 1)))
        with self.assertRaises(ValueError):
            image.transformed(h.Mapping.U)

    def test_full_frame_upload_preserves_transparent_bytes(self):
        raw = bytes((i % 256 for i in range(16 * 16 * 4)))
        with display() as d:
            with d.frame() as f:
                f.upload(raw)
            self.assertEqual(d.snapshot(), raw)

    def test_rgb_and_padded_rows(self):
        im = h.Image(2, 2)
        im.upload(bytes((1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12)), format="RGB", row_stride=8)
        self.assertEqual(im.tobytes(), bytes((1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255)))

    def test_raw_blit_copies_input_synchronously(self):
        pixels = bytearray((42, 43, 44, 255) * 256)
        with display() as d:
            with d.frame() as f:
                f.blit(pixels, width=16, height=16)
                pixels[:] = bytes(len(pixels))
            self.assertEqual(d.snapshot(), bytes((42, 43, 44, 255)) * 256)

    def test_alpha(self):
        im = h.Image(1, 1, bytes((200, 40, 80, 128)))
        with display() as d:
            with d.frame() as f:
                f.clear((0, 0, 0, 0)).blit(im)
            self.assertEqual(d.snapshot()[:4], bytes((200, 40, 80, 128)))
            with d.frame() as f:
                f.clear((0, 0, 0)).blit(im)
            self.assertEqual(d.snapshot()[:4], bytes((100, 20, 40, 255)))

    def test_views_pin_allocation_and_block_native_access(self):
        im = h.Image(2, 2)
        view = im.view()
        child = view[4:]
        view.release()
        with self.assertRaises(BufferError):
            im.close()
        with self.assertRaises(h.BusyError):
            im.upload(bytes(16))
        with self.assertRaises(h.BusyError):
            im.tobytes()
        with display() as d:
            with d.frame() as f:
                with self.assertRaises(h.BusyError):
                    f.blit(im)
        child[:] = bytes((1, 2, 3, 4)) * 3
        child.release()
        self.assertEqual(im.tobytes()[4:], bytes((1, 2, 3, 4)) * 3)
        im.close()
        im.close()

    def test_bad_buffers(self):
        im = h.Image(2, 2)
        for data in (bytes(15), array("f", [1, 2, 3, 4]), memoryview(bytes(32))[::2], memoryview(bytes(16))[::-1]):
            with self.subTest(data=type(data)), self.assertRaises(ValueError):
                im.upload(data)
        with self.assertRaises(ValueError):
            im.upload(bytes(16), row_stride=1)
        with self.assertRaises(ValueError):
            im.upload(bytes(16), format="BGRA")

    def test_native_retention_after_wrapper_close(self):
        im = h.Image(16, 16, bytes((200, 201, 202, 255)) * 256)
        batch = h.DrawList().blit(im)
        im.close()
        del im
        gc.collect()
        with display() as d:
            with d.frame() as f:
                f.draw(batch)
            self.assertEqual(d.snapshot()[:4], bytes((200, 201, 202, 255)))

    def test_hwc_buffer(self):
        buf = memoryview(bytes((1, 2, 3, 255)) * 4).cast("B", (2, 2, 4))
        im = h.Image(2, 2, buf)
        self.assertEqual(im.tobytes(), buf.tobytes())
        with self.assertRaises(ValueError):
            h.Image(1, 4, buf)

    def test_blit_destination_dimensions(self):
        im = h.Image(2, 2, bytes((200, 40, 80, 255)) * 4)
        with display(16, 16) as d:
            with d.frame() as f:
                f.clear((0, 0, 0)).blit(im, x=2, y=3, width=6, height=4)
            snap = d.snapshot()
            for y in range(16):
                for x in range(16):
                    off = (y * 16 + x) * 4
                    inside = 2 <= x < 8 and 3 <= y < 7
                    expected = bytes((200, 40, 80, 255)) if inside else bytes((0, 0, 0, 255))
                    self.assertEqual(snap[off:off + 4], expected)
            raw = bytes((10, 220, 30, 255)) * 4
            with d.frame() as f:
                f.clear((0, 0, 0)).blit(raw, x=1, y=1, width=2, height=2, dst_width=5, dst_height=3)
            snap = d.snapshot()
            for y in range(16):
                for x in range(16):
                    off = (y * 16 + x) * 4
                    inside = 1 <= x < 6 and 1 <= y < 4
                    expected = bytes((10, 220, 30, 255)) if inside else bytes((0, 0, 0, 255))
                    self.assertEqual(snap[off:off + 4], expected)
            with d.frame() as f:
                with self.assertRaises(ValueError):
                    f.blit(im, width=4, dst_width=4)
                with self.assertRaises(ValueError):
                    f.blit(im, width=0, height=4)
                with self.assertRaises(ValueError):
                    f.blit(im, scale=0)
                with self.assertRaises(ValueError):
                    f.blit(im, dst_height=-2)
        im.close()


class RetainedTests(unittest.TestCase):
    def test_autonomous_and_single_producer(self):
        batch = h.DrawList().clear((11, 22, 33))
        with display() as d:
            p = d.play(batch)
            batch.close()  # C worker retains the list, not a Python callback.
            time.sleep(0.08)
            self.assertGreaterEqual(d.stats()["submitted"], 2)
            with self.assertRaises(h.BusyError):
                with d.frame():
                    pass
            with self.assertRaises(h.BusyError):
                d.play(h.DrawList())
            p.stop(1)
            self.assertEqual(d.snapshot()[:4], bytes((11, 22, 33, 255)))
            with d.frame() as f:
                f.clear()
            p2 = d.play(h.DrawList().clear())
            with self.assertRaises(h.StateError):
                p.stop()
            p2.stop(1)

    def test_gil_released_during_single_native_wait(self):
        with display() as d:
            p = d.play(h.DrawList().clear())
            counter = [0]
            stop = threading.Event()
            ready = threading.Event()
            def work():
                ready.set()
                while not stop.is_set():
                    counter[0] += 1
            t = threading.Thread(target=work)
            t.start()
            ready.wait(1)
            before = counter[0]
            with self.assertRaises(TimeoutError):
                d._runtime.wait_content(150)
            after = counter[0]
            stop.set()
            t.join(2)
            self.assertGreater(after - before, 100)
            p.stop(1)

    def test_mutation_at_frame_boundaries(self):
        batch = h.DrawList().clear((1, 2, 3))
        with display() as d:
            p = d.play(batch)
            batch.clear((4, 5, 6))
            time.sleep(0.06)
            p.stop(1)
            self.assertEqual(d.snapshot()[:4], bytes((4, 5, 6, 255)))

    def test_primitives_and_scene_retention(self):
        for name in ("cube", "tetrahedron", "octahedron", "pyramid", "cylinder", "sphere", "torus", "plane"):
            with self.subTest(name=name):
                scene = h.Scene3D(ambient=(1, 1, 1))
                mesh = h.Mesh.primitive(name)
                instance = scene.add(mesh, angular_velocity=(0, 0.5, 0))
                camera = h.Camera(position=(3, 2, 5))
                light = scene.directional_light(shadows=name == "cube")
                light.set(direction=(-2, -3, -4), intensity=0.7)
                batch = h.DrawList().clear().render(scene, camera)
                mesh.close()
                instance.transform.close()
                scene.close()
                camera.close()
                with display(64, 64) as d:
                    with d.frame() as f:
                        f.draw(batch, time=0.5)
                    self.assertGreater(sum(d.snapshot()[0::4]), 0)

    def test_bulk_geometry_and_nonblocking_submission(self):
        batch = h.DrawList().clear().lines_buffer(array("f", [0, 1, 15, 1]), (12, 34, 56))
        with display() as d:
            self.assertTrue(d.try_submit(batch))
            self.assertEqual(d.snapshot()[(16+5)*4:(16+6)*4], bytes((12, 34, 56, 255)))
            batch.points_buffer(array("f", [2, 3]), (90, 80, 70), replace=True)
            with d.frame() as f:
                f.draw(batch)
            self.assertEqual(d.snapshot()[(3*16+2)*4:(3*16+3)*4], bytes((90, 80, 70, 255)))
            batch.reset().clear((1, 2, 3))
            with d.frame() as f:
                f.draw(batch)
            self.assertEqual(d.snapshot()[:4], bytes((1, 2, 3, 255)))
            p = d.play(batch)
            with self.assertRaises(h.BusyError):
                d.try_submit(batch)
            p.stop(1)
        for data in (array("f", [math.nan, 0]), array("i", [0, 1]), array("f", [0])):
            with self.assertRaises(ValueError):
                h.DrawList().points_buffer(data, (1, 2, 3))

    def test_camera_matrix_and_degenerate_view(self):
        camera = h.Camera(aspect=1)
        matrix = camera.project(h.Transform())
        self.assertEqual(len(matrix), 16)
        self.assertTrue(all(math.isfinite(v) for v in matrix))
        camera.target = camera.position
        with self.assertRaises(ValueError):
            camera.project(h.Transform())
        scene = h.Scene3D()
        scene.add(h.Mesh.cube())
        with display() as d:
            with self.assertRaises(ValueError):
                with d.frame() as f:
                    f.render(scene, camera)

    def test_bulk_transforms(self):
        scene = h.Scene3D()
        instance = scene.add(h.Mesh.cube())
        scene.set_transforms(array("f", [1, 2, 3, 0, .5, 0, 2, 2, 2]))
        self.assertEqual(instance.transform.position, (1, 2, 3))
        self.assertEqual(instance.transform.scale, (2, 2, 2))
        with self.assertRaises(ValueError):
            scene.set_transforms(array("f", [1, 2, 3, 0, .5, 0, 0, 2, 2]))
        with self.assertRaises(ValueError):
            scene.set_transforms(array("f", [1, 2, 3]))

    def test_pause_resume_and_stop_while_paused(self):
        with display(fps=120) as d:
            p = d.play(h.DrawList().clear())
            p.ready(1)
            p.pause()
            time.sleep(.03)  # allow any in-flight boundary to complete
            before = d.stats()["submitted"]
            time.sleep(.04)
            self.assertEqual(d.stats()["submitted"], before)
            self.assertTrue(d.stats()["paused"])
            p.resume()
            time.sleep(.03)
            self.assertGreater(d.stats()["submitted"], before)
            p.pause()
            p.stop(1)

    def test_bounded_camera_lights_and_geometry(self):
        camera = h.Camera()
        for name, value in (("fov_y", 1e-30), ("aspect", 1e-30), ("z_near", 1e-30)):
            with self.assertRaises(ValueError):
                setattr(camera, name, value)
        light = h.Scene3D().directional_light()
        for kwargs in ({"direction": (0, 0, 0)}, {"color": (2, 0, 0)}, {"shadow_zoom": 1e-30}):
            with self.assertRaises(ValueError):
                light.set(**kwargs)
        for data in (array("f", [-1, 0]), array("f", [.5, 0]), array("f", [65536, 0])):
            with self.assertRaises(ValueError):
                h.DrawList().points_buffer(data, (1, 2, 3))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional NumPy not installed")
    def test_numpy_uploads_and_descendant_views_pin_storage(self):
        import numpy as np
        source = np.arange(16, dtype=np.uint8).reshape(2, 2, 4)
        image = h.Image(2, 2, source)
        mapped = image.numpy()
        mapped[0, 0] = (1, 2, 3, 255)
        descendant = mapped[0]
        del mapped
        gc.collect()
        with self.assertRaises(BufferError):
            image.close()
        del descendant
        gc.collect()
        self.assertEqual(image.tobytes()[:4], bytes((1, 2, 3, 255)))
        image.close()
        with display(2, 2) as d:
            with d.frame() as frame:
                frame.upload(source)
            self.assertEqual(d.snapshot(), source.tobytes())
        with self.assertRaises((ValueError, BufferError)):
            h.Image(2, 2, source[:, ::-1])
        with self.assertRaises((TypeError, ValueError)):
            h.Image(2, 2, source.astype(np.uint16))
        h.Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
               faces=np.array([[0, 1, 2]], dtype=np.uint32)).close()

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "optional Pillow not installed")
    def test_pillow_adapter_is_an_independent_copy(self):
        image = h.Image(2, 2, bytes((13, 27, 91, 255)) * 4)
        copy = image.pillow()
        image.upload(bytes((1, 2, 3, 4)) * 4)
        image.close()
        self.assertEqual(copy.getpixel((0, 0)), (13, 27, 91, 255))
        copy.close()

    def test_misaligned_native_buffers_rejected(self):
        data = memoryview(bytearray(13))[1:].cast("f")
        with self.assertRaises(ValueError):
            h.Mesh(data)

    def test_embedded_nul_image_path_rejected(self):
        with self.assertRaises(ValueError):
            h.Image.load("/tmp/hub75-nonexistent\0ignored")

    def test_mesh_buffer_validation(self):
        vertices = array("f", [-1, -1, 0, 1, -1, 0, 0, 1, 0])
        mesh = h.Mesh(vertices, faces=array("I", [0, 1, 2]))
        mesh.set_color((200, 30, 50))
        with self.assertRaises(ValueError):
            h.Mesh(vertices, faces=array("I", [0, 1, 3]))
        with self.assertRaises(ValueError):
            h.Mesh(array("d", vertices), faces=array("I", [0, 1, 2]))
        with self.assertRaises(ValueError):
            h.Mesh(array("f", [float("nan"), 0, 0]))
        with self.assertRaises(ValueError):
            h.Mesh.primitive("sphere", subdivisions=30)

    def test_scene_zbuffer_occludes_by_depth(self):
        scene = h.Scene3D(ambient=(1, 1, 1))
        near = h.Mesh.cube()
        near.set_color((255, 0, 0))
        far = h.Mesh.cube()
        far.set_color((0, 0, 255))
        # Near red cube added BEFORE far larger blue cube must stay in front.
        scene.add(near, h.Transform(position=(0, 0, 1.5)))
        scene.add(far, h.Transform(position=(0, 0, -1.5), scale=(2, 2, 2)))
        cam = h.Camera(position=(0, 0, 5), target=(0, 0, 0), aspect=1)
        with display(32, 32) as d:
            with d.frame() as f:
                f.clear((0, 0, 0)).render(scene, cam)
            px = d.snapshot()[(16 * 32 + 16) * 4:(16 * 32 + 16) * 4 + 4]
            self.assertGreater(px[0], 200)
            self.assertLess(px[2], 50)

    def test_custom_mesh_receives_directional_lighting(self):
        vertices = array("f", [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0])
        faces = array("I", [0, 1, 2, 0, 2, 3])
        quad = h.Mesh(vertices, faces=faces)
        scene = h.Scene3D(ambient=(0, 0, 0))
        scene.add(quad)
        light = scene.directional_light((0, 0, -1), color=(1, 1, 1), intensity=1.0)
        cam = h.Camera(position=(0, 0, 5), target=(0, 0, 0), aspect=1)
        center = (16 * 32 + 16) * 4
        with display(32, 32) as d:
            with d.frame() as f:
                f.clear((0, 0, 0)).render(scene, cam)
            lit = d.snapshot()[center:center + 3]
            self.assertTrue(all(ch > 200 for ch in lit), lit)
            light.set(direction=(0, 0, 1))
            with d.frame() as f:
                f.clear((0, 0, 0)).render(scene, cam)
            dark = d.snapshot()[center:center + 3]
            self.assertEqual(dark, bytes((0, 0, 0)))

    def test_play_video_shader_validation(self):
        with display() as d:
            with self.assertRaises(ValueError):
                d.play_video("missing.mp4", fxaa=True)
            with self.assertRaises(ValueError):
                d.play_video("", shader="missing.glsl")
            with self.assertRaises(ValueError):
                d.play_video("missing.mp4", shader="")

    def test_cpu_unsupported_media(self):
        if h.capabilities()["shader"]:
            self.skipTest("GPU build")
        with display() as d:
            with self.assertRaises(h.UnsupportedError):
                d.play_shader("missing.glsl")
            with self.assertRaises(h.UnsupportedError):
                d.play_shader("missing.glsl", fxaa=True)
            with self.assertRaises(h.UnsupportedError):
                d.play_video("missing.mp4")
            with self.assertRaises(h.UnsupportedError):
                d.play_video("missing.mp4", shader="missing.glsl")


class ReentrantArgumentTests(unittest.TestCase):
    def test_conversion_closes_draw_list(self):
        batch = h.DrawList()
        class Number:
            def __float__(self):
                batch.close()
                return 0.0
        with self.assertRaises(h.StateError):
            batch.line(Number(), 0, 1, 1, (1, 2, 3))

    @unittest.skipIf(sys.version_info < (3, 12), "Python-level buffer exporters need 3.12+")
    def test_buffer_callback_cannot_leave_a_dangling_native_pointer(self):
        image = h.Image(2, 2)
        scene = h.Scene3D()
        batch = h.DrawList()
        for resource, data, upload in (
            (image, bytes(16), image.upload),
            (scene, array("f", [1]*9), scene.set_transforms),
            (batch, array("f", [1]*4), lambda data: batch.lines_buffer(data, (1, 2, 3))),
        ):
            class Exporter:
                def __buffer__(self, flags):
                    resource.close()
                    return memoryview(data)
            with self.assertRaises(h.StateError):
                upload(Exporter())


class SubprocessTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "requires compiler for interrupted-start shim")
    def test_interrupted_start_cleans_up_before_enter_fails(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "slow.c"
            library = Path(td) / "slow.so"
            source.write_text('''
#include <dlfcn.h>
#include <unistd.h>
#include <stdlib.h>
int h75_runtime_start(void *r, void *e) {
    void *handle=dlopen(getenv("H75_START_SHIM_LIBRARY"),RTLD_NOW|RTLD_NOLOAD);
    int (*next)(void*,void*)=handle?dlsym(handle,"h75_runtime_start"):NULL;
    if(!next)return 1;
    usleep(100000);int result=next(r,e);dlclose(handle);return result;
}
''')
            subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(library), "-ldl"], check=True)
            code = '''
import hub75gpu as h, os, signal, threading, time
original=signal.getsignal(signal.SIGINT)
with open('/proc/self/maps') as maps:
    os.environ['H75_START_SHIM_LIBRARY']=next(line.split(None,5)[-1].strip() for line in maps if '/librpihub75' in line)
d=h.Display(h.DisplayConfig(offscreen=True))
t=threading.Thread(target=lambda: (time.sleep(.02),os.kill(os.getpid(),signal.SIGINT)))
t.start()
try:
    d.start()
except KeyboardInterrupt:
    pass
else:
    raise AssertionError("startup did not deliver KeyboardInterrupt")
t.join()
assert d.closed and d.state==h.DisplayState.CLOSED
assert signal.getsignal(signal.SIGINT) is original
'''
            subprocess.run([sys.executable, "-X", "faulthandler", "-c", code],
                           env=dict(os.environ, LD_PRELOAD=(os.environ.get("LD_PRELOAD", "")+":"+str(library)).strip(":")),
                           check=True, timeout=10)

    def run_script(self, source, timeout=10):
        return subprocess.run([sys.executable, "-X", "faulthandler", "-c", source],
                              text=True, capture_output=True, timeout=timeout)

    def test_native_heap_types_participate_in_module_gc(self):
        result = self.run_script('''
import hub75gpu as h, gc, sys, weakref
native=h._native
native.cycle=native.Runtime({'offscreen':True})
native.cycle.start()
native.image_cycle=native.image(2,2)
assert gc.is_tracked(native.cycle) and gc.is_tracked(native.image_cycle)
ref=weakref.ref(native)
sys.modules.pop('hub75gpu._native')
del h._native, native
gc.collect()
assert ref() is None, 'module/type/instance cycle leaked a native session'
print('collected')
''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("collected", result.stdout)

    def test_bad_config_cannot_exit_interpreter(self):
        result = self.run_script("import hub75gpu as h\ntry: h.Display(h.DisplayConfig(width=0))\nexcept ValueError: print('alive')")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("alive", result.stdout)

    def test_keyboard_interrupt_closes_workers(self):
        source = '''
import hub75gpu as h, os, signal, threading, time
try:
    with h.Display(h.DisplayConfig(offscreen=True)) as d:
        p=d.play(h.DrawList().clear())
        def interrupt():
            time.sleep(.1)
            os.kill(os.getpid(), signal.SIGINT)
        t=threading.Thread(target=interrupt); t.start()
        p.wait()
except KeyboardInterrupt:
    t.join()
    assert d.closed
    print('clean interrupt')
'''
        result = self.run_script(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("clean interrupt", result.stdout)

    def test_subinterpreter_rejected(self):
        result = self.run_script('''
import hub75gpu as h
from pathlib import Path
try:
    import _interpreters as s
    modern=True
except ImportError:
    import _xxsubinterpreters as s
    modern=False
interpreter=s.create()
code='import sys;sys.path.insert(0,'+repr(str(Path(h.__file__).parent.parent))+');import hub75gpu'
try:
    if modern:
        error=s.run_string(interpreter, code)
        assert error is not None and error.type.__name__=='ImportError', error
        assert 'subinterpreters' in error.msg
    else:
        try:
            s.run_string(interpreter, code)
        except s.RunFailedError as error:
            assert 'subinterpreter' in str(error)
        else:
            raise AssertionError('subinterpreter unexpectedly supported')
    print('rejected')
finally:
    s.destroy(interpreter)
''')
        if "No module named '_xxsubinterpreters'" in result.stderr:
            self.skipTest("no subinterpreter test module")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("rejected", result.stdout)


class Phase2Tests(unittest.TestCase):
    def test_panel_calibration_validation_and_weighted_plan(self):
        cfg = h.DisplayConfig(
            width=128, height=64, panel_width=64, panel_height=64,
            ports=1, chains=2, offscreen=True,
            output_mode=h.OutputMode.WEIGHTED_BCM_PLANE_MAJOR,
            brightness=64, auto_trim_dark=True, frame_pause_us=200,
            panel_scales=((1.0, 1.0, 1.0), (0.8, 0.9, 1.0)),
            panel_offsets=((0, 0, 0), (-5, 0, 5)),
            panel_types=(0, 1),
        )
        cfg.validate()
        h.validate_config(cfg)
        plan = cfg.weighted_plan()
        self.assertEqual(set(plan), {"active_bits", "effective_drive", "max_lut_value",
                                     "est_cycle_us", "est_refresh_hz"})
        self.assertGreaterEqual(plan["active_bits"], 8)
        self.assertLess(plan["active_bits"], 11)
        self.assertGreater(plan["effective_drive"], 0.0)
        self.assertLessEqual(plan["effective_drive"], 1.0)
        self.assertGreater(plan["max_lut_value"], 0)
        self.assertGreater(plan["est_cycle_us"], 0)
        expected_hz = 1e6 / (plan["est_cycle_us"] + 200)
        self.assertAlmostEqual(plan["est_refresh_hz"], expected_hz, places=4)

        # Equal-slot rejects weighted_plan()
        with self.assertRaises(ValueError):
            h.DisplayConfig(offscreen=True).weighted_plan()

        # Calibration error cases (no silent truncation)
        for bad in (
            dict(panel_scales=((1.1, 1.0, 1.0),)),
            dict(panel_scales=((-0.1, 1.0, 1.0),)),
            dict(panel_scales=((float("nan"), 1.0, 1.0),)),
            dict(panel_offsets=((128, 0, 0),)),
            dict(panel_offsets=((-128, 0, 0),)),
            dict(panel_scales=((1.0, 1.0, 1.0),), panel_offsets=((0, 0, 0), (1, 1, 1))),
            dict(panel_types=(0, 1)),
            dict(chains=2, panel_scales=((1.0, 1.0, 1.0), (0.5, 0.5, 0.5)), panel_types=(0, 2)),
            dict(ports=3, chains=9, panel_scales=((1.0, 1.0, 1.0), (0.5, 0.5, 0.5))),
            dict(panel_scales=((1.0, 1.0, 1.0),) * 9),
        ):
            with self.assertRaises((ValueError, TypeError)):
                h.DisplayConfig(offscreen=True, **bad).validate()

        # Offsets alone default scales to 1.0
        h.DisplayConfig(offscreen=True, chains=2,
                        panel_offsets=((0, 0, 0), (-3, 4, 5)),
                        panel_types=(0, 1)).validate()

    def test_upload_frame_fast_path(self):
        with display(8, 8) as d:
            rgba = b"".join(bytes((i % 251, (i * 3) % 251, (i * 7) % 251, 220))
                            for i in range(64))
            d.upload_frame(rgba, format="RGBA", timeout=1)
            self.assertEqual(d.snapshot(), rgba)

            # RGB24 with custom padded row_stride
            stride = 8 * 3 + 4
            rows = []
            for y in range(8):
                row = b"".join(bytes((x * 10, y * 20, 77)) for x in range(8)) + b"\x99" * 4
                rows.append(row)
            d.upload_frame(b"".join(rows), format="RGB", row_stride=stride, timeout=1)
            snap = d.snapshot()
            expected = b"".join(bytes((x * 10, y * 20, 77, 255))
                                for y in range(8) for x in range(8))
            self.assertEqual(snap, expected)

            # Errors
            with self.assertRaises(ValueError):
                d.upload_frame(rgba, format="BGR")
            with self.assertRaises(ValueError):
                d.upload_frame(rgba[:-1], format="RGBA")
            with d.frame():
                with self.assertRaises(h.BusyError):
                    d.upload_frame(rgba, timeout=0)

        with self.assertRaises(h.StateError):
            d.upload_frame(rgba)

    def test_3d_mesh_colors_zbuffer_lights_velocity_and_debug(self):
        with display(32, 32) as d:
            cam = h.Camera(position=(0, 0, 5), target=(0, 0, 0), aspect=1.0)
            scene = h.Scene3D(ambient=(1.0, 1.0, 1.0))
            self.assertTrue(scene.zbuffer_enabled)

            near_mesh = h.Mesh.cube()
            far_mesh = h.Mesh.cube()
            # Test per-face colors via both sequence of tuples and uint8 buffer
            near_mesh.set_colors([(240, 10, 10)] * 12)
            far_mesh.set_colors(bytes((10, 10, 240)) * 12)
            with self.assertRaises(ValueError):
                near_mesh.set_colors([(255, 0, 0)] * 5)

            near_inst = scene.add(near_mesh, h.Transform(position=(0, 0, 1.5)),
                                  angular_velocity=(0.1, 0.2, 0.3))
            far_inst = scene.add(far_mesh, h.Transform(position=(0, 0, -1.5), scale=(2, 2, 2)))
            self.assertEqual(near_inst.id, 0)
            self.assertEqual(far_inst.id, 1)
            self.assertAlmostEqual(near_inst.angular_velocity[0], 0.1, places=5)
            near_inst.angular_velocity = (0.0, 0.0, 0.0)
            self.assertEqual(near_inst.angular_velocity, (0.0, 0.0, 0.0))
            with self.assertRaises(AttributeError):
                near_inst.id = 42  # type: ignore[misc]

            # Z-buffer enabled: near red cube stays in front of far blue cube
            with d.frame() as f:
                f.clear().render(scene, cam)
            px = d.snapshot()
            center = (16 * 32 + 16) * 4
            self.assertGreater(px[center], 200)
            self.assertLess(px[center + 2], 50)

            # Z-buffer disabled: far blue cube drawn second overwrites center
            scene.zbuffer_enabled = False
            self.assertFalse(scene.zbuffer_enabled)
            with d.frame() as f:
                f.clear().render(scene, cam)
            px_noz = d.snapshot()
            self.assertGreater(px_noz[center + 2], 200)
            self.assertLess(px_noz[center], 50)
            scene.zbuffer_enabled = True

            # Light getters & pose
            light = scene.directional_light((-1, -1, -1), color=(0.5, 0.75, 1.0),
                                            intensity=1.5, shadows=True)
            self.assertAlmostEqual(light.intensity, 1.5, places=5)
            self.assertTrue(light.casts_shadows)
            self.assertTrue(light.shadow_enabled)
            self.assertAlmostEqual(light.color[0], 0.5, places=5)
            light.intensity = 2.0
            light.shadow_zoom = 0.75
            light.shadow_enabled = False
            self.assertAlmostEqual(light.intensity, 2.0, places=5)
            self.assertAlmostEqual(light.shadow_zoom, 0.75, places=5)
            self.assertFalse(light.shadow_enabled)
            light.shadow_enabled = True
            light.set_pose((0, 5, 0), (0, 0, 0))
            self.assertAlmostEqual(light.direction[0], 0.0, places=5)
            self.assertAlmostEqual(light.direction[1], -1.0, places=5)
            self.assertAlmostEqual(light.direction[2], 0.0, places=5)
            with self.assertRaises(ValueError):
                light.set_pose((1, 1, 1), (1, 1, 1))

            # Debug checker overlay visibly changes pixels
            scene.set_debug_checker(True, tile_px=4, strength=0.5, color=(0, 255, 0))
            with d.frame() as f:
                f.clear().render(scene, cam)
            px_chk = d.snapshot()
            self.assertNotEqual(px_chk, px)
            scene.set_debug_checker(False)

            # Debug shadow vis + cross-thread deferred shadowmap PNG dump
            scene.set_debug_shadow_vis(True, light=light, strength=0.5,
                                       lit_color=(0, 255, 0), shadow_color=(255, 0, 0))
            with self.assertRaises(ValueError):
                scene.set_debug_shadow_vis(True, light=99)

            if h.capabilities()["png"]:
                with tempfile.TemporaryDirectory() as td:
                    sm_path = Path(td) / "sm_bg.png"
                    scene.dump_shadowmap(light, sm_path)
                    batch = h.DrawList().clear().render(scene, cam)
                    p = d.play(batch)
                    p.ready(2)
                    deadline = time.monotonic() + 2.0
                    while not sm_path.exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    p.stop(2)
                    self.assertTrue(sm_path.exists())
                    self.assertTrue(sm_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_2d_rect_circle_blit_subrect_sine_and_png_save(self):
        with display(16, 16) as d:
            # Rect + circle + alpha blending + clipping without wrap
            with d.frame() as f:
                f.clear((0, 0, 0, 255))
                f.rect(3, 3, -2, -2, (200, 100, 50, 255))
                f.rect(2, 2, 4, 4, (0, 0, 255, 128))
                f.circle(11, 11, 3, (0, 255, 0, 255), filled=True)
                f.circle(11, 11, 3, (255, 255, 255, 128), filled=False)
                f.circle(0, 15, 0, (255, 0, 0, 255), filled=False)
                with self.assertRaises(ValueError):
                    f.rect(0.5, 0, 2, 2, (255, 0, 0))  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    f.circle(8, 8, -1, (255, 0, 0))
            px = d.snapshot()
            self.assertEqual(px[:4], bytes((200, 100, 50, 255)))
            self.assertEqual(px[(15 * 16 + 15) * 4:(15 * 16 + 15) * 4 + 3], b"\x00\x00\x00")
            self.assertEqual(px[(15 * 16 + 0) * 4:(15 * 16 + 0) * 4 + 4], bytes((255, 0, 0, 255)))
            p_card = (11 * 16 + 14) * 4
            self.assertTrue(126 <= px[p_card] <= 130 and px[p_card + 1] == 255)

            # Sub-rect blit & sine blit
            atlas = h.Image(4, 4)
            atlas_bytes = b"".join(
                bytes((250, 10, 20, 255) if (x >= 2 and y >= 2) else (10, 250, 20, 255))
                for y in range(4) for x in range(4)
            )
            atlas.upload(atlas_bytes)
            with d.frame() as f:
                f.clear()
                f.blit(atlas, x=4, y=4, src_rect=(2, 2, 2, 2))
                with self.assertRaises(ValueError):
                    f.blit(atlas, x=0, y=0, src_rect=(3, 3, 2, 2))
                with self.assertRaises(ValueError):
                    f.blit(atlas, x=0, y=0, scale=2, sine=(1, 2, 1))
                with self.assertRaises(ValueError):
                    f.blit(atlas, x=0, y=0, src_rect=(0, 0, 2, 2), sine=(1, 2, 1))
            px_sub = d.snapshot()
            p44 = (4 * 16 + 4) * 4
            self.assertGreater(px_sub[p44], 230)
            self.assertLess(px_sub[p44 + 1], 40)

            batch = h.DrawList().clear().blit(atlas, x=4, y=6, sine=(1.0, 2.0, 2.0))
            with d.frame() as f:
                f.draw(batch, time=0.0)
            s0 = d.snapshot()
            with d.frame() as f:
                f.draw(batch, time=0.5)
            s1 = d.snapshot()
            self.assertNotEqual(s0, s1)

            if h.capabilities()["png"]:
                with tempfile.TemporaryDirectory() as td:
                    img_path = Path(td) / "atlas.png"
                    mv = atlas.view()
                    try:
                        with self.assertRaises(h.BusyError):
                            atlas.save(img_path)
                    finally:
                        mv.release()
                    atlas.save(img_path)
                    loaded = h.Image.load(img_path)
                    self.assertEqual(loaded.tobytes(), atlas_bytes)
                    loaded.close()

                    snap_path = Path(td) / "snap.png"
                    d.save_snapshot(snap_path)
                    snap_loaded = h.Image.load(snap_path)
                    self.assertEqual(snap_loaded.tobytes(), s1)
                    snap_loaded.close()
                    with self.assertRaises(OSError):
                        atlas.save(Path(td) / "no_such_dir" / "out.png")
            atlas.close()


if __name__ == "__main__":
    unittest.main()
