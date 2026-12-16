set -eu
NSS_ROOT="$PWD"
NSS_NDK="$HOME/Library/Android/sdk/ndk/30.0.15729638"
NSS_VGF_BUILD="$PWD/.cache/nss-dec/vgf"
NSS_ART="$PWD/.cache/nss-dec"
cmake -S "$NSS_ROOT/.cache/src/vgf-lib-0.11.0" -B "$NSS_VGF_BUILD" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NSS_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release \
  -DFLATBUFFERS_PATH="$NSS_ROOT/.cache/src/vgf-flatbuffers" \
  -DML_SDK_VGF_LIB_BUILD_TESTS=OFF -DML_SDK_VGF_LIB_BUILD_TOOLS=OFF \
  -DML_SDK_VGF_LIB_BUILD_SHARED=OFF \
  -DCMAKE_INSTALL_PREFIX="$NSS_ART/vgf-install" \
  -DCMAKE_INSTALL_INCLUDEDIR=include -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$NSS_VGF_BUILD" --parallel 8
cmake --install "$NSS_VGF_BUILD"
