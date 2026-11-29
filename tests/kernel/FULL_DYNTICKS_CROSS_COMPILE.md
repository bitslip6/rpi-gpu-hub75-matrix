# Pi 5 full-dynticks kernel: desktop cross-compilation plan

**Status: plan only. No kernel configuration, build, installation, host tuning or
reboot has been performed by creating this document.** Run phases separately,
review their output, and stop at each gate. Desktop distribution, connection and
recovery details must be confirmed before execution.

## Goal and non-goals

Build a separate, recoverable kernel that supports `nohz_full=3` and RCU callback
offload. Continue using the existing userspace weighted RIO scanner, with only
its GPIO thread pinned to CPU3 and shader/decoder/mapper work on CPUs0–2.

Keep the source version, PIO patch, 16 KiB pages, preemption model, HZ=250,
firmware, DTBs, overlays and application settings unchanged where possible.
No PREEMPT_RT conversion, IRQ-off module, FIFO policy, governor change, global
memory locking, RT-throttle adjustment, watchdog disabling or new GPIO backend.
Full dynticks reduces periodic scheduling ticks; it does not mask all interrupts
or guarantee bounded OE exposure/MMIO latency.

Related documents:
- `DEPLOY.md`: earlier PIO deployment procedure; historical status statements
  there do not describe the current already-installed experimental kernel.
- `RIO_KERNEL_PLAN.md`: K0 configuration/isolation work; later module/IRQ-masking
  phases are NOT part of this plan.
- `../README-configure-system.md`: persistent isolation ownership and restoration.
- Exact source: `Documentation/timers/no_hz.rst`, `kernel/time/Kconfig`,
  `kernel/rcu/Kconfig`, and `init/Kconfig` at the pinned commit below.

## Verified starting point (planning-session snapshot)

| Item | Value |
| --- | --- |
| Running release | `6.18.54-v8-16k-pioexp+` |
| Base source commit | `703bc4e92a9f98d797f0289bf2adb1e8b04c4bbb` in raspberrypi/linux |
| Preserved bundle | `/home/cory/pioexp-unpack.druinI/` on the Pi |
| Correct seed configuration | `provenance/kernel.config` in that bundle |
| Existing source changes | `provenance/source.patch` in that bundle |
| Previous cross compiler | `aarch64-linux-gnu-gcc (GCC) 16.1.0`, build host `cory@omarchy` |
| Current image / initramfs | `/boot/firmware/kernel-pioexp.img`, `initramfs-pioexp` |
| Current boot isolation | `isolcpus=domain,managed_irq,3 irqaffinity=0,1,2` |
| Current missing capability | `CONFIG_NO_HZ_FULL` disabled; no active full-dynticks mask |

The installed `/boot/config-6.18.54-v8-16k-pioexp+` matches the bundle's
`provenance/kernel.config`:

```text
bc9fbcafb1ec8596f14d445a5ae8d5910292253cefaa95e3d5a3531658f76c83
```

The installed image matches the bundle's `boot/kernel-pioexp.img`:

```text
05b58e739f584f84df1c88ba453ab7989a85240a695325d465d70b56aacb122f
```

Recheck these identities before execution. The bundle's `pi-running.config`
records the earlier pre-patch kernel, NOT the correct current-build seed.
`/home/cory/linux` is a different 6.12.67 tree and must not be reused/reset.

## Phase 0 — agree on the desktop and recovery procedure

Confirm:
1. Desktop OS/distribution and architecture. Prefer the previous Linux x86-64
   build machine. A Linux VM/container is possible on another OS, but its
   toolchain, filesystem capacity and transfer path need separate confirmation.
2. Pi SSH target, desktop workspace and desired build-job limit.
3. AArch64 GCC/binutils availability; preferably reuse the previous toolchain.
4. At least roughly 20–30 GiB free desktop workspace, plus adequate RAM. Check
   actual growth; this is headroom, not a guaranteed size requirement.
5. A verified off-device SD backup and access to another machine/card reader.
   Local/serial recovery is preferable to relying solely on SSH.

Do not build on the Pi or change its working boot/isolation state during phases
1–5. Do not run display output automatically during any phase.

## Phase 1 — copy an immutable input/recovery bundle to the desktop

Create a NEW workspace, for example `$HOME/kernel-builds/hub75-nohz-6.18.54`.
Refuse to reuse a nonempty build/staging directory from another kernel.

Copy from the Pi using scp/rsync:

```text
pioexp-unpack.druinI/provenance/kernel.config
pioexp-unpack.druinI/provenance/source.patch
pioexp-unpack.druinI/provenance/source-commit.txt
pioexp-unpack.druinI/provenance/compiler.txt
pioexp-unpack.druinI/provenance/kernelrelease.txt
```

Also save the current `uname -a`, image/config hashes, `modinfo rp1_pio`, boot
`config.txt` and single-line `cmdline.txt` off-device. Preserve the current image
and initramfs, or the complete boot partition/SD backup, as recovery artifacts.
Keep privileged isolation ownership journals securely backed up with their
permissions; they are evidence, not journals to replay after reboot.

Verify transferred hashes against the Pi. Treat `kernel.config` and
`source.patch` as read-only inputs. Apply ONLY `source.patch`; do not also apply
`heavy-tx-burst4.patch`, which would duplicate the same existing source change.

**Gate:** exact source/config/patch identity and off-device recovery verified.

## Phase 2 — prepare the desktop toolchain and pinned source

Required tools include:
- Native host C/C++ compiler, make, git, bc, bison, flex, Perl and Python3.
- A supported AArch64 GCC/binutils cross toolchain, normally prefix
  `aarch64-linux-gnu-`.
- Host OpenSSL and libelf development headers, xz, cpio, kmod and archive tools.
- ncurses development headers if using menuconfig.

The saved config enables `CONFIG_GCC_PLUGINS=y`. Verify that plugin headers for
this CROSS compiler are installed; do not silently disable the feature to work
around a missing dependency. For example, inspect:

```bash
aarch64-linux-gnu-gcc -dumpmachine
aarch64-linux-gnu-gcc --version
aarch64-linux-gnu-ld --version
aarch64-linux-gnu-gcc -print-file-name=plugin
```

The plugin directory should contain `include/gcc-plugin.h`. Host C++ tooling must
be compatible with the plugin headers. Package names depend on the desktop distro
and compiler version, so choose them after confirming phase 0. The seed uses
`CONFIG_DEBUG_INFO_NONE=y`, not BTF; do not add debug/BTF features for this test.

In a NEW source directory:

```bash
git init
git remote add origin https://github.com/raspberrypi/linux.git
git fetch --depth=1 origin 703bc4e92a9f98d797f0289bf2adb1e8b04c4bbb
git checkout --detach FETCH_HEAD
git apply --check /absolute/path/to/input/source.patch
git apply /absolute/path/to/input/source.patch
```

Record the source commit and resulting source diff. Do not update to a moving
branch or substitute a newer source version during this experiment.

**Gate:** expected source diff only; compiler target is AArch64 and dependencies
are complete. No Pi-side package changes are needed to cross-compile.

## Phase 3 — make and review a separate output configuration

Use separate absolute paths:

```bash
SRC=/absolute/path/to/workspace/src
OUT=/absolute/path/to/workspace/out
INPUT=/absolute/path/to/workspace/input
STAGE=/absolute/path/to/workspace/stage
```

These directories belong to this new build only. Keep the source tree otherwise
unbuilt so `O=` does not collide with an in-source configuration.

```bash
mkdir -p "$OUT" "$STAGE"
cp "$INPUT/kernel.config" "$OUT/.config"
"$SRC/scripts/config" --file "$OUT/.config" \
  --disable NO_HZ_IDLE \
  --enable NO_HZ_FULL \
  --disable RCU_NOCB_CPU_DEFAULT_ALL \
  --set-str LOCALVERSION '-v8-16k-pioexp-nohz' \
  --disable LOCALVERSION_AUTO

make -C "$SRC" O="$OUT" ARCH=arm64 \
  CROSS_COMPILE=aarch64-linux-gnu- olddefconfig

"$SRC/scripts/diffconfig" "$INPUT/kernel.config" "$OUT/.config"
make -s -C "$SRC" O="$OUT" ARCH=arm64 \
  CROSS_COMPILE=aarch64-linux-gnu- kernelrelease
```

Required resolved results:

```text
CONFIG_NO_HZ_FULL=y
CONFIG_RCU_NOCB_CPU=y
CONFIG_VIRT_CPU_ACCOUNTING_GEN=y
CONFIG_CONTEXT_TRACKING_USER=y
CONFIG_CPU_ISOLATION=y
CONFIG_SMP=y
CONFIG_HIGH_RES_TIMERS=y
# CONFIG_NO_HZ_IDLE is not set
# CONFIG_TICK_CPU_ACCOUNTING is not set
# CONFIG_RCU_NOCB_CPU_DEFAULT_ALL is not set
```

In this exact source, `NO_HZ_FULL` selects RCU offload and virtual accounting;
virtual accounting selects user context tracking. Do not force hidden symbols
or enable RCU_EXPERT unnecessarily. Verify resolved results rather than trusting
the scripts/config input.

Keep 16 KiB pages, HZ=250, existing PREEMPT (not PREEMPT_RT), RP1_PIO=m,
MODVERSIONS and the other existing drivers/security/safety choices. Review every
additional toolchain/dependency/default change; stop on an unexpected loss of
GCC plugins or a driver. Do not auto-accept unrelated differences.

The release must have the new `-pioexp-nohz` identity and differ from ALL installed
kernel releases. A trailing `+` can depend on git/source state; record the actual
`kernelrelease` and use that exact string everywhere, never a guessed release.

**Gate:** reviewed configuration diff and unique release identity.

## Phase 4 — cross-compile and stage entirely on the desktop

Use an agreed bounded job count (`JOBS=8` is an example, not a requirement):

```bash
JOBS=8
make -C "$SRC" O="$OUT" ARCH=arm64 \
  CROSS_COMPILE=aarch64-linux-gnu- -j"$JOBS" Image modules dtbs

KREL=$(make -s -C "$SRC" O="$OUT" ARCH=arm64 \
  CROSS_COMPILE=aarch64-linux-gnu- kernelrelease)

make -C "$SRC" O="$OUT" ARCH=arm64 \
  CROSS_COMPILE=aarch64-linux-gnu- \
  INSTALL_MOD_PATH="$STAGE" DEPMOD=true modules_install
```

No sudo is needed. `INSTALL_MOD_PATH` is mandatory: never install the ARM modules
into the desktop's `/lib/modules`. Defer dependency generation to the Pi with
its native depmod. Do not copy any old Module.symvers into this build.

Collect in the staging tree:

```text
boot/kernel-pioexp-nohz.img             <- OUT/arch/arm64/boot/Image
lib/modules/<actual KREL>/...            <- staged matching modules
provenance/kernel.config                <- OUT/.config
provenance/kernelrelease.txt
provenance/source-commit.txt
provenance/source.patch
provenance/config.diff
provenance/Module.symvers                <- NEW build
provenance/System.map                   <- NEW build
provenance/compiler.txt and host-tools.txt
provenance/build.log
```

Capture build output with a pipeline that preserves make's failure status (for
example, bash `set -o pipefail` before `make ... | tee ...`). Do not package a
failed build. Remove only generated `build`/`source` symlinks inside the NEW staged
module directory if present; they must not refer to desktop paths on the Pi.

Verify module ELF architecture is AArch64 and module vermagic begins with the
exact KREL; check rp1_pio still advertises `heavy_tx_burst4_sm`. Build DTBs as a
consistency check but do NOT deploy them for this same-source/config-only test.
No firmware/overlay replacement is planned.

Generate SHA256SUMS for all regular package files (excluding the manifest itself)
and archive the relative staging tree, then hash the archive. Include all modules,
not just rp1_pio. Do not run Pi initramfs generation on the desktop: its host hooks
could select the wrong architecture, root storage drivers or local configuration.

**Gate:** successful complete build, architecture/vermagic checks, provenance,
package hashes, and enough Pi space for the new modules and initramfs.

## Phase 5 — transfer and verify on the Pi, without switching kernels

Transfer the archive/checksum to a NEW incoming directory. Verify its checksum,
inspect archive paths and symlinks, and extract as a normal user into a NEW
review directory. Refuse absolute paths, `..` traversal, unexpected file types or
files outside the expected boot/lib/modules/provenance layout. Verify internal
SHA256SUMS and KREL, config and source identities again.

Do not extract an unreviewed archive as root into `/`. Do not install new
artifacts over any current kernel release or existing nohz filenames.

**Gate:** transferred package verified; working display and old kernel untouched.

## Phase 6 — manually approved deployment and isolation-profile migration

This is the first phase that changes the Pi. Stop all display/PIO applications,
prevent any automatic display startup, keep recovery available and save a fresh
off-device known-good boot snapshot. Do not hot-unload RP1/PIO/DMA drivers.

The existing persistent isolation installer owns boot-related backups, including
checks on firmware config/image identity. Changing kernel selection first could
make its old restoration refuse. Use a controlled migration, not stacked manual
isolation journals:

1. On the OLD kernel, with its OLD image selection still intact, inspect
   `sudo ./configure-system.py --status` and review the saved state.
2. Explicitly restore that profile using `sudo ./configure-system.py --restore`.
   Require successful completion; do not force past ownership conflicts. Preserve
   its journal. This restores only owned changes, not factory defaults.
3. Review the restored cmdline; save a second snapshot. It must remain one line,
   preserve unrelated/root/PIO arguments, and contain no duplicate/conflicting
   isolation parameters. Do not assume restoration removed all earlier manual
   settings. Record the desired baseline before selecting the new kernel.
4. Install ONLY the new module directory after checking
   `/lib/modules/$KREL` does not exist. Install the new config as
   `/boot/config-$KREL` and System.map as `/boot/System.map-$KREL`.
5. Run native `sudo depmod -a "$KREL"` and inspect `modinfo -k "$KREL" rp1_pio`.
6. Copy the image to the NEW `kernel-pioexp-nohz.img`; create the NEW matching
   `initramfs-pioexp-nohz` with native `mkinitramfs -o ... "$KREL"` on the Pi.
   Verify the initramfs contains this release and the required root-storage/
   filesystem support. Review all warnings. Check boot-partition free space.
7. Edit the effective existing Pi 5 kernel-selection stanza, preserving unrelated
   directives and avoiding duplicate conflicting selections:

   ```ini
   [pi5]
   auto_initramfs=0
   kernel=kernel-pioexp-nohz.img
   initramfs initramfs-pioexp-nohz followkernel
   [all]
   ```

8. Manually authorize the FIRST reboot: new kernel capability, no newly added
   `nohz_full`/`rcu_nocbs` arguments yet. Keep GPIO applications stopped. Verify
   release, modules, driver/root/network/GPU health and logs before continuing.
9. On the NEW kernel, review `sudo ./configure-system.py --dry-run`, then explicitly
   reconfigure with `sudo ./configure-system.py`. The tool archives its restored
   old state and creates a fresh ownership baseline for this new image/config.
   It should establish:

   ```text
   isolcpus=domain,managed_irq,3 irqaffinity=0,1,2 nohz_full=3 rcu_nocbs=3
   ```

   Verify the new `/boot/config-$KREL` is present and matches the packaged config;
   the installer uses it to establish actual kernel capabilities. Do not manually
   append arguments and then pretend the tool owns their original values.
10. Manually authorize the SECOND reboot to activate full dynticks and validate
    the automatically reapplied runtime isolation profile.

This deliberate two-boot sequence separates kernel bootability from enabling the
new policy. No full-dynticks setting is added to the old unsupported kernel.
`nohz_full=3` also selects RCU callback offload in this source; explicit
`rcu_nocbs=3` documents the intended CPU set.

**Gate:** both boots healthy, intended kernel selected, no profile ownership or
hardware-health failures. Stop on warnings/errors rather than launching output.

## Phase 7 — verify capability, then operator-controlled display A/B

Check without GPIO output first:

```text
uname -r                                      -> exact new KREL
/boot/config-<KREL>                            -> reviewed config
/proc/cmdline                                 -> intended arguments
/sys/devices/system/cpu/isolated               -> CPU3
/sys/devices/system/cpu/nohz_full              -> CPU3
rpihub75-isolation.service / boot journal      -> successful runtime apply
kernel logs                                   -> no rejected arguments/stalls/errors
```

Verify effective IRQ/workqueue placement and the affinity of RCU callback/GP
workers, not just their names: a worker named for CPU3 must not execute its
callback work there. Use the project's read-only isolation audit; do not add a
second apply/restore controller.

For the visual comparison, retain the same shader, 192x192 / three-chain /
three-port topology, 11 bits, 130 ns, CIE and brightness 64:

```bash
taskset -c 0-2 env PYTHONPATH=python python3 -m hub75gpu \
  --mode shader --file shaders/cartoon.glsl \
  --gpio --acknowledge-wiring --gpio-cpu 3 \
  --output-mode weighted-bcm \
  --pwm-bits 11 --pwm-lsb-ns 130 --color-curve cie --brightness 64 \
  --width 192 --height 192 --panel-width 64 --panel-height 64 \
  --chains 3 --ports 3 --fps 60 --seconds 30
```

Physical execution is MANUAL opt-in only. No automatic GPIO test or timing/scope
harness is introduced by this plan. Record final stats, user-visible artifacts,
shutdown/blanking and kernel health. Compare CPU3 architectural-timer/IPI counter
deltas over equal active-scan intervals, sampled from CPUs0–2; lifetime counts or
idle-only snapshots are not evidence that the busy scanner's tick was suppressed.
Avoid intrusive tracing/profiling in the first visual A/B run.

Full dynticks normally needs a single runnable task on CPU3 and few kernel
transitions. The scanner's direct AArch64 counter reads and MMIO stores are
compatible with mostly-userspace execution, but queue semaphore operations,
allocation on startup, faults and other activity can still enter the kernel.
POSIX CPU-time timers and some profiling workloads can prevent tick suppression.
Expect a large reduction in periodic tick activity, not zero arch_timer IRQs:
one-shot events, required kernel work, IPIs and other interrupts still exist.

## Rollback

- Keep the existing image, initramfs and `/lib/modules/6.18.54-v8-16k-pioexp+`
  unchanged. Do not delete experimental artifacts until recovery is verified.
- If the new kernel is running, stop applications and restore its NEW isolation
  profile while its recorded image/config selection still matches. Resolve any
  restoration conflict explicitly; do not overwrite private journals.
- Restore the off-device known-good OLD `config.txt` AND `cmdline.txt`, preserving
  their pairing. The latter avoids leaving unsupported nohz arguments on the
  old kernel. Manually reboot, then verify the old release and health.
- Re-establish/review the persistent isolation service on the old kernel before
  resuming display output; restored boot files alone do not restore a removed
  runtime-profile service. Never replay an older boot's runtime journal.
- If the new kernel will not boot, use the card reader to restore both known-good
  FAT boot files. After recovery, review isolation service/journal state before
  attempting further configuration; do not assume a failed experiment left it
  identical to the original setup.

## Completion criteria

1. Reproducible desktop build and checksum-verified package, with unique release.
2. Separate bootable image, modules and initramfs; old kernel retained.
3. Supported NO_HZ_FULL/RCU configuration and active CPU3 membership verified.
4. Existing isolation tool migrated without falsifying ownership or recovery.
5. Reduced active-scan tick interference and acceptable visual output observed;
   no claim of interrupt-free output or electrical timing validation.
6. Stop/blanking and rollback verified before treating the kernel as the default.
