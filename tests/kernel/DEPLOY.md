# Deploying the heavy-TX burst experiment

This procedure builds a **complete kernel and matching modules with a new release
name**. It does not replace the installed stock module or use old distro headers.
Run commands manually, stopping on errors. No deployment has been performed by
writing this document. Patch compilation/runtime behavior is not yet validated.

## 0. Recovery and safety — required

- Back up the SD card externally and verify the backup can be read/restored.
  A copy of boot files on the same SD card is NOT a full backup.
- Have another machine/card reader available to edit the FAT boot partition if
  the Pi will not boot. Serial/local console access is strongly recommended.
- Keep panels disconnected; only the scope is attached. Stop applications using
  GPIO/PIO. Never hot-unload PIO/DMA to switch variants.
- Use a reliable power supply and cooling. Have sufficient disk space for a full
  kernel build, staged modules and initramfs; allow roughly 10–15 GiB or more.
  The previously observed 17 GiB free is potentially tight: monitor it or use
  external storage. Do not allow a build to fill the root filesystem.

Record and preserve the current boot configuration:

```sh
uname -a
modinfo rp1_pio
cp /boot/firmware/config.txt "$HOME/config.txt.before-pioexp"
cp /boot/firmware/cmdline.txt "$HOME/cmdline.txt.before-pioexp"
sudo cp /boot/firmware/config.txt /boot/firmware/config.txt.before-pioexp
sudo cp /boot/firmware/cmdline.txt /boot/firmware/cmdline.txt.before-pioexp
```

Copy those backups off the Pi too. Review config.txt, including included files,
for existing `kernel=`, `initramfs`, `auto_initramfs`, `device_tree`, `os_prefix`
and conditional sections. The example boot stanza below assumes the normal
`/boot/firmware` layout, no custom os_prefix, and a Pi 5. Adapt conflicting boot
settings before proceeding; do not blindly append it to a custom boot setup.

## 1. Obtain the actual running configuration

`CONFIG_IKCONFIG=m` is enabled in the matching defconfig. Loading the independent
`configs` module exposes the embedded running-kernel config; this does not reload
PIO or DMA:

```sh
sudo modprobe configs
test -r /proc/config.gz || { echo 'STOP: exact config unavailable'; exit 1; }
zcat /proc/config.gz > "$HOME/pioexp-running.config"
grep -E 'CONFIG_(ARM64_16K_PAGES|RP1_PIO|LOCALVERSION|MODVERSIONS)' \
    "$HOME/pioexp-running.config"
```

If the module is missing or config cannot be obtained, STOP and obtain/extract
the config from the matching kernel build/image. Do not substitute 6.18.50
headers/config or silently use defconfig. Verify 16 KiB pages and RP1_PIO=m.

## 2. Fetch pinned source and apply the patch

```sh
sudo apt-get update
sudo apt-get install git build-essential bc bison flex libssl-dev libelf-dev \
    libncurses-dev dwarves cpio kmod initramfs-tools

mkdir -p "$HOME/kernel-pioexp"
cd "$HOME/kernel-pioexp"
git init
git remote add origin https://github.com/raspberrypi/linux.git
git fetch --depth=1 origin 703bc4e92a9f98d797f0289bf2adb1e8b04c4bbb
git checkout --detach FETCH_HEAD

PATCH=/home/cory/rpi-gpu-hub75-matrix/tests/kernel/heavy-tx-burst4.patch
git apply --check "$PATCH"
git apply "$PATCH"
./scripts/checkpatch.pl --no-tree "$PATCH"
```

Review any checkpatch diagnostics; fix substantive issues before building. A
plain unified diff may also produce non-code formatting/commit-header warnings.
The draft patch has only passed an application check so far.

## 3. Build with a separate kernel release

```sh
cd "$HOME/kernel-pioexp"
cp "$HOME/pioexp-running.config" .config
./scripts/config --set-str LOCALVERSION '-v8-16k-pioexp'
./scripts/config --disable LOCALVERSION_AUTO
make olddefconfig
make -s kernelrelease
```

Expected release: `6.18.54-v8-16k-pioexp`. STOP if it equals the installed release
or unexpectedly differs; investigate before installing anything. Preserve the
original config and review changes introduced by olddefconfig.

```sh
# Use fewer jobs if memory/temperature is a problem.
make -j4 Image modules dtbs
make -s kernelrelease > pioexp-kernelrelease.txt
git diff > pioexp-source.diff
cc --version > pioexp-compiler.txt
sha256sum .config arch/arm64/boot/Image > pioexp-build.sha256
```

Build failure is a stop gate, not a reason to force-load a module. A full build
creates matching symbol versions for this new kernel/module set. Do not install
only the newly built rp1-pio.ko into the stock kernel's module directory.

## 4. Stage separate boot artifacts

These commands install new-version modules, not the running kernel's modules:

```sh
cd "$HOME/kernel-pioexp"
KREL=$(make -s kernelrelease)
test "$KREL" = '6.18.54-v8-16k-pioexp' || exit 1
test ! -e "/lib/modules/$KREL" || { echo 'STOP: release already installed'; exit 1; }
sudo make modules_install
sudo depmod -a "$KREL"
modinfo -k "$KREL" rp1_pio
sudo cp arch/arm64/boot/Image /boot/firmware/kernel-pioexp.img
sudo mkinitramfs -o /boot/firmware/initramfs-pioexp "$KREL"
lsinitramfs /boot/firmware/initramfs-pioexp | grep "$KREL"
sync
```

Verify modinfo's vermagic matches the new release and includes the
`heavy_tx_burst4_sm` parameter. Review initramfs creation warnings; do not boot an
incomplete initramfs or one lacking storage/root filesystem support.

Keep the existing DTBs, overlays and RP1 firmware unchanged for A/B testing.
They came from the firmware revision associated with this source commit. Do not
replace all boot files with build output. If that provenance no longer matches,
stop and establish a matched kernel/DT/firmware set before booting.

## 5. Boot A: patched kernel, experiment OFF

Leave cmdline.txt unchanged (no burst parameter yet). In config.txt, after
reviewing existing kernel/initramfs directives, add an effective final stanza:

```ini
[pi5]
auto_initramfs=0
kernel=kernel-pioexp.img
initramfs initramfs-pioexp followkernel
[all]
```

Recheck the complete file and its includes for conflicts. Then:

```sh
sync
sudo reboot
```

After reconnecting:

```sh
uname -r
modinfo rp1_pio
cat /sys/module/rp1_pio/parameters/heavy_tx_burst4_sm
sudo dmesg --color=never
```

Expect new kernel release and parameter **-1**. If the module is not loaded,
`sudo modprobe rp1_pio`, then check again. STOP on unexpected kernel/module,
missing /dev/pio0, or kernel errors.

Run the unchanged test suite, pin-free first:

```sh
cd /home/cory/rpi-gpu-hub75-matrix
python3 tests/pio_baseline.py
# Only if that succeeds; scope operation is manual:
python3 tests/pio_baseline.py --output
```

Save the two result-directory names as **A / patched-off**. Default-heavy DMACTRL
should have low watermark 0; light should have 4. Compare A against stock before
attributing any later change to the burst option.

## 6. Boot B: same kernel, SM0 experiment ON

Edit `/boot/firmware/cmdline.txt`, preserving its existing contents and its
**single-line** format. Append this token, separated by a space:

```text
rp1_pio.heavy_tx_burst4_sm=0
```

Do not add a global modprobe.d setting that could affect the stock rollback
kernel. Reboot rather than unloading/reloading PIO or DMA:

```sh
sync
sudo reboot
```

Verify the experimental release and read-only parameter **0**. Run one pin-free
smoke test before the full suite:

```sh
cd /home/cory/rpi-gpu-hub75-matrix
./build/release/pio_hub75_scope 5 8 256
sudo dmesg --color=never | tail -80
```

Required observations:
- The test claims **SM0**.
- Experiment log reports the actual heavy channel (normally dma2chan0/1),
  **burst=4**, **bytes=16**, submitted DMACTRL **0x80000104**.
- GET DMACTRL reports low watermark 4 (previous firmware reported 0xc0000104).
- No DMA/non-idle/failed-stop errors. Log values reflect programmed settings,
  not direct hardware burst measurement; scope testing is still needed.

If the parameter remains -1, the test claims another SM, or no matching log
appears, STOP: the intended experiment has not been established. Do not interpret
throughput as a burst-4 result.

Then run the same pin-free suite and manual GPIO suite as A. Save result-directory
names as **B / heavy4-on**. Light cases remain controls. Do not change PIO program,
chunk size, divider, firmware, CPU tuning or scope setup between A and B.

For A-B-A confirmation, remove only the parameter token, reboot and repeat A.
Only after stable A/B tests should divider <=3 or different chunks be attempted.

## 7. Roll back

To disable only the experiment: remove the command-line parameter and reboot;
the patched kernel defaults to off.

To restore the original kernel selection and command line while the Pi is up:

```sh
sudo cp /boot/firmware/config.txt.before-pioexp /boot/firmware/config.txt
sudo cp /boot/firmware/cmdline.txt.before-pioexp /boot/firmware/cmdline.txt
sync
sudo reboot
```

If it will not boot, power off, mount the SD FAT partition on another computer,
and restore **both** files from those backups. The FAT partition root contains
config.txt/cmdline.txt directly (not under a /boot/firmware subdirectory there).
Restoring cmdline.txt matters: the stock driver does not know the experimental
parameter. Original kernel images, modules and firmware were not overwritten.
Verify the original release and /dev/pio0 after rollback. Leave experimental
artifacts in place until the recovery is confirmed; remove them later if desired.

## Interpretation

Use the manual pattern-derived scope rates as the working baseline, as agreed.
Record submission rates separately and retain the unresolved discrepancy. GPIO17
alone cannot verify RGB data ordering/freshness/setup/hold. Abort on kernel errors;
never call an aborted/stalled run a throughput result. No valid 20 Mword/s claim
can be made at divider 4 with this three-instruction PIO program.
