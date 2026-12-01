#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
signing=(--force --sign -)
notary_profile=""
if [[ "$#" != 0 ]]; then
 if [[ "$#" != 3 || "$1" != --notarize || "${2:-}" != "Developer ID Application: "* || -z "${3:-}" ]]; then
  echo 'Usage: tools/native/package.sh [--notarize "Developer ID Application: ..." keychain-profile]' >&2
  exit 2
 fi
 identities="$(security find-identity -v -p codesigning)"
 if [[ "$identities" != *"\"$2\""* ]]; then
  echo 'The requested Developer ID Application signing identity is unavailable in the keychain.' >&2
  exit 1
 fi
 signing=(--force --options runtime --timestamp --sign "$2")
 notary_profile="$3"
 xcrun --find notarytool >/dev/null
 xcrun --find stapler >/dev/null
fi
remove_rpaths() {
 local binary="$1" paths path
 paths="$(otool -l "$binary" | awk '
  $1 == "cmd" && $2 == "LC_RPATH" { in_rpath=1; next }
  in_rpath && $1 == "path" {
   sub(/^[[:blank:]]*path[[:blank:]]/, "")
   sub(/[[:blank:]]+\(offset [0-9]+\)$/, "")
   print
   in_rpath=0
  }
 ')"
 while IFS= read -r path; do
  if [[ -n "$path" ]]; then install_name_tool -delete_rpath "$path" "$binary"; fi
 done <<< "$paths"
}
source tools/native/dependencies.sh
ROOT="$PWD"
PACKAGE_PYTHON="${TURBOCIDER_BUILD_PYTHON:-python3}"
OUT="${TURBOCIDER_BUILD_OUTPUT_DIR:-${TURBOCIDER_NATIVE_OUT:-$ROOT/build/native}}"
if [[ "$OUT" != /* ]]; then OUT="$ROOT/$OUT"; fi
# Check before replacing an existing App. Instrumented calibration builds are
# never distributable, even when their catalog compatibility key matches.
"$PACKAGE_PYTHON" tools/native/check_release_binary.py \
 --library "$OUT"/libturbocider.dylib \
 --manifest "$OUT"/runtime-build/runtime-build-manifest.json
DIST="${TURBOCIDER_PACKAGE_OUTPUT_DIR:-$ROOT/dist}"
if [[ "$DIST" != /* ]]; then DIST="$ROOT/$DIST"; fi
MLX_LICENSE_PATH="${MLX_LICENSE_PATH:-}"
if [[ -z "$MLX_LICENSE_PATH" ]]; then
 shopt -s nullglob
 mlx_license_candidates=("$MLX_ROOT"/../mlx-*.dist-info/licenses/LICENSE)
 shopt -u nullglob
 [[ ${#mlx_license_candidates[@]} -eq 1 ]] || {
  echo "Cannot identify one MLX license; set MLX_LICENSE_PATH" >&2
  exit 1
 }
 MLX_LICENSE_PATH="${mlx_license_candidates[0]}"
fi
[[ -f "$MLX_LICENSE_PATH" ]] || {
 echo "MLX license is missing: $MLX_LICENSE_PATH" >&2
 exit 1
}
"$PACKAGE_PYTHON" tools/native/check_package_in_use.py \
 --app "$DIST/TurboCider.app" --cli "$DIST/cli"
relay_packaged=0
linked_libraries="$(otool -L "$OUT/libturbocider.dylib")"
if grep -q 'libtorch_cpu.dylib' <<< "$linked_libraries"; then
 [[ -n "$TURBOCIDER_RELAY_TORCH_ROOT" ]] || {
  echo 'Set TURBOCIDER_RELAY_TORCH_ROOT to the LibTorch SDK used for this RelayVSR build.' >&2
  exit 1
 }
 relay_packaged=1
fi
PACKAGE_BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
mkdir -p "$DIST"
DESTINATION="$DIST"
STAGE="$(mktemp -d "$DIST/.turbocider-package.XXXXXXXX")"
published=0
cleanup() {
 if [[ "$published" == 1 || ! -e "$STAGE/.previous" ]]; then
  rm -rf "$STAGE"
 else
  printf 'Previous package retained at %s\n' "$STAGE/.previous" >&2
 fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
DIST="$STAGE"
APP="$DIST/TurboCider.app"
BIN="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
mkdir -p "$BIN" "$RES" "$DIST/cli"
# Copy file data explicitly so archives never carry build-machine metadata
# that another ZIP reader could unpack as unsealed AppleDouble sidecars.
cp -X "$OUT"/TurboCiderNativeApp "$BIN/"
cp -X assets/branding/AppIcon.icns assets/branding/LogoMark.png "$RES/"
mkdir -p "$RES/ModelBrands"
cp -X assets/branding/model-brands/* "$RES/ModelBrands/"
cp -X assets/config/local-streaming-profile.json "$RES/"
mkdir -p "$RES/MiniApps"
cp -RX assets/mini-apps/people-studio assets/mini-apps/pose-studio "$RES/MiniApps/"
cp -RX assets/web-studio "$RES/WebStudio"
# Optional native-only image autoencoders. Never package conversion scripts,
# .pth/pickle checkpoints, or a Python runtime. Users may also select their own
# converted safetensors through the App without rebuilding it.
TINY_VAE_DIR="${TURBOCIDER_TINY_VAE_DIR:-$ROOT/models/tiny-vae}"
for architecture in taef1 taeqi2_1; do
 if [[ -f "$TINY_VAE_DIR/$architecture.safetensors" ]]; then
  mkdir -p "$RES/tiny-vae"
  cp -X "$TINY_VAE_DIR/$architecture.safetensors" "$RES/tiny-vae/"
 fi
done
cp -X "$OUT"/turbocider "$BIN/"
for folder in "$BIN" "$DIST/cli"; do
 cp -X "$OUT"/turbocider-library "$folder/"
 cp -X "$OUT"/libturbocider.dylib "$folder/"
 cp -X "$OUT"/h3-quantize-stream-cache "$folder/"
 cp -X "$MLX_ROOT/lib/libmlx.dylib" "$MLX_ROOT/lib/libjaccl.dylib" "$folder/"
 resources="$folder"
 if [[ "$folder" == "$BIN" ]]; then resources="$RES"; fi
 cp -X "$MLX_ROOT/lib/mlx.metallib" "$OUT"/h3_shaders.metal "$OUT"/ltx_shaders.metal "$resources/"
 if [[ "$folder" == "$BIN" ]]; then
  # Native loaders resolve these names alongside the binaries.
  for resource in mlx.metallib h3_shaders.metal ltx_shaders.metal; do
   ln -s "../Resources/$resource" "$folder/$resource"
  done
 fi
 cp -X "$OUT"/ltx-video-finalizer "$OUT"/ltx-video-vae-decode "$folder/"
 if [[ "$relay_packaged" == 1 ]]; then
  relay_lib="$TURBOCIDER_RELAY_TORCH_ROOT/lib"
  for relay_name in torch torch_cpu c10 omp; do
   cp -X "$relay_lib/lib${relay_name}.dylib" "$folder/"
  done
  for library in "$folder/libtorch.dylib" "$folder/libtorch_cpu.dylib" "$folder/libc10.dylib" "$folder/libomp.dylib"; do
   remove_rpaths "$library"
  done
 fi
 for binary in "$folder"/{libturbocider.dylib,libmlx.dylib,libjaccl.dylib,ltx-video-finalizer,ltx-video-vae-decode,h3-quantize-stream-cache}; do
  remove_rpaths "$binary"
  install_name_tool -add_rpath @loader_path "$binary"
 done
done
cp -X "$OUT"/turbocider "$DIST/cli/"
# LoRA conversion/merge scripts are release-pipeline tools only.  They are
# intentionally not copied into the App bundle: production sessions accept
# provenance-verified premerged checkpoints and never launch Python.
cp -X native/THIRD_PARTY_NOTICES.md "$RES/"
cp -X THIRD_PARTY_NOTICES/splash-ane.md "$RES/Splash-ANE-NOTICE.md"
cp -X THIRD_PARTY_NOTICES/Apache-2.0.txt "$RES/Splash-Apache-2.0.txt"
cp -X THIRD_PARTY_NOTICES/mlx-steel-attention.md "$RES/MLX-Steel-Attention-NOTICE.md"
cp -X THIRD_PARTY_NOTICES/Apache-2.0.txt "$RES/Apache-2.0.txt"
cp -X LICENSE "$RES/TurboCider-LICENSE.txt"
cp -X "$MLX_LICENSE_PATH" "$RES/MLX-LICENSE.txt"
cp -X "$RES/THIRD_PARTY_NOTICES.md" "$RES/MLX-LICENSE.txt" "$DIST/cli/"
cp -X "$RES/Splash-ANE-NOTICE.md" "$RES/Splash-Apache-2.0.txt" "$DIST/cli/"
cp -X "$RES/MLX-Steel-Attention-NOTICE.md" "$RES/Apache-2.0.txt" "$DIST/cli/"
cp -X native/licenses/FastVideo-LICENSE.txt native/licenses/TAEHV-LICENSE.txt "$RES/"
cp -X native/licenses/TAESD-LICENSE.txt "$RES/"
cp -X native/licenses/TAESD-LICENSE.txt "$DIST/cli/"
cp -X native/licenses/FastVideo-LICENSE.txt native/licenses/TAEHV-LICENSE.txt "$DIST/cli/"
cp -X "$RES/TurboCider-LICENSE.txt" "$DIST/cli/"
if [[ "$relay_packaged" == 1 ]]; then
 relay_licenses=(native/licenses/RelayVSR-LICENSE.txt native/licenses/PyTorch-LICENSE.txt
                 native/licenses/LLVM-OpenMP-LICENSE.txt)
 cp -X "${relay_licenses[@]}" "$RES/"
 cp -X "${relay_licenses[@]}" "$DIST/cli/"
fi
PACKAGE_MIN_MACOS="$("$PACKAGE_PYTHON" tools/native/package_bundle.py minimum \
 --requested="${TURBOCIDER_PACKAGE_MIN_MACOS:-}" \
 "$BIN"/{TurboCiderNativeApp,turbocider,turbocider-library,h3-quantize-stream-cache,ltx-video-finalizer,ltx-video-vae-decode} "$BIN"/*.dylib)"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>org.turbocider.native</string>
<key>CFBundleName</key><string>TurboCider</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundleExecutable</key><string>TurboCiderNativeApp</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.2.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>TurboCiderBuildDate</key><string>${PACKAGE_BUILD_DATE}</string>
<key>LSMinimumSystemVersion</key><string>${PACKAGE_MIN_MACOS}</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSLocalNetworkUsageDescription</key><string>让同一局域网中的手机、平板或电脑连接 TurboCider 网页工作台。</string>
<key>UTExportedTypeDeclarations</key><array><dict>
<key>UTTypeIdentifier</key><string>org.turbocider.studio-reference</string>
<key>UTTypeDescription</key><string>TurboCider reference image ordering</string>
<key>UTTypeConformsTo</key><array><string>public.data</string></array>
</dict></array>
</dict></plist>
PLIST
for folder in "$BIN" "$DIST/cli"; do
 for binary in "$folder"/{turbocider,turbocider-library,h3-quantize-stream-cache,ltx-video-finalizer,ltx-video-vae-decode} "$folder"/*.dylib; do
  codesign "${signing[@]}" "$binary"
 done
done
codesign "${signing[@]}" "$APP"
codesign --verify --deep --strict "$APP"

# Pure-Python HTTP adapter and ComfyUI nodes; no model/runtime dependencies.
"$PACKAGE_PYTHON" tools/comfyui/package.py --output-dir "$DIST/comfyui" >/dev/null
if [[ -n "$notary_profile" ]]; then
 zip="$DIST/TurboCider-macOS.zip"
 ditto -c -k --keepParent "$APP" "$DIST/.notary-upload.zip"
 if ! xcrun notarytool submit "$DIST/.notary-upload.zip" --wait --output-format json \
   --keychain-profile "$notary_profile" > "$DIST/.notary-response.json"; then
  cat "$DIST/.notary-response.json" >&2
  exit 1
 fi
 "$PACKAGE_PYTHON" -c '
import json, sys
result = json.load(sys.stdin)
print("Notarization:", result.get("status"), result.get("id"), file=sys.stderr)
sys.exit(0 if result.get("status") == "Accepted" else 1)
' < "$DIST/.notary-response.json"
 xcrun stapler staple "$APP"
 ditto -c -k --keepParent "$APP" "$zip"
 mkdir "$DIST/.verification"
 ditto -x -k "$zip" "$DIST/.verification"
 verified_app="$DIST/.verification/TurboCider.app"
 codesign --verify --deep --strict "$verified_app"
 xcrun stapler validate "$verified_app"
 if command -v syspolicy_check >/dev/null; then
  syspolicy_check distribution "$verified_app"
 else
  spctl --assess --type execute "$verified_app"
 fi
 "$PACKAGE_PYTHON" tools/native/package_bundle.py publish --include-zip "$STAGE" "$DESTINATION"
else
 "$PACKAGE_PYTHON" tools/native/package_bundle.py publish "$STAGE" "$DESTINATION"
fi
published=1
if [[ -n "$notary_profile" ]]; then
 printf 'Notarized App archive: %s\n' "$DESTINATION/TurboCider-macOS.zip"
else
 printf 'Local ad-hoc signed App: %s\n' "$DESTINATION/TurboCider.app"
fi
printf 'Packaged minimum macOS: %s\n' "$PACKAGE_MIN_MACOS"
printf 'Packaged ComfyUI integration: %s\n' "$DESTINATION/comfyui"
