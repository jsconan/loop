.PHONY: rebuild rebuild-census verify verify-source verify-bridge-source verify-census-source
.PHONY: verify-toolchain

library ?= proxy_bridge.dylib
# Keep the packaged artifacts within the loader's 160 KiB read ceiling.
max_library_bytes := 163840

rebuild verify-bridge-source:
	@set -eu; \
	temporary=$$(mktemp ./proxy_bridge.XXXXXXXX); \
	trap 'rm -f "$$temporary"' EXIT; \
	xcrun --sdk macosx clang -dynamiclib -arch arm64 -arch x86_64 \
		-mmacosx-version-min=11.0 -Wall -Wextra -Werror -Os \
		-Wl,-install_name,@rpath/proxy_bridge.dylib \
		-framework Security -framework CoreFoundation -lobjc \
		proxy_bridge.c trust_bridge.c semaphore_bridge.c cleanup_bridge.c -o "$$temporary"; \
	codesign --force --sign - --timestamp=none \
		--identifier com.jsconan.loop.compat "$$temporary"; \
	$(MAKE) verify library="$$temporary"; \
	if test "$@" = verify-bridge-source; then \
		cmp proxy_bridge.dylib "$$temporary"; \
	else \
		chmod 644 "$$temporary"; \
		mv "$$temporary" proxy_bridge.dylib; \
	fi
	shasum -a 256 proxy_bridge.dylib

verify-source: verify-bridge-source verify-census-source
verify-bridge-source verify-census-source: verify-toolchain

verify-toolchain:
	@set -eu; \
	if test "$$(xcrun --sdk macosx --show-sdk-version)" != 27.2 || \
	   test "$$(xcrun --sdk macosx clang --version | awk 'NR == 1 {print $$NF}')" != '(clang-2100.4.1.1)' || \
	   test "$$(xcrun --sdk macosx ld -version_details | awk -F '"' '$$2 == "version" {print $$4; exit}')" != 27106.1; then \
		printf '%s\n' 'Source verification requires macOS SDK 27.2, clang-2100.4.1.1 and ld 27106.1.' >&2; \
		exit 1; \
	fi

rebuild-census verify-census-source:
	@set -eu; \
	temporary=$$(mktemp ./census.XXXXXXXX); \
	trap 'rm -f "$$temporary"' EXIT; \
	xcrun --sdk macosx clang -dynamiclib -arch arm64 -arch x86_64 \
		-mmacosx-version-min=11.0 -Wall -Wextra -Werror -O3 -fvisibility=hidden \
		-Wl,-install_name,@rpath/census.dylib census.c -o "$$temporary"; \
	codesign --force --sign - --timestamp=none \
		--identifier com.jsconan.loop.census "$$temporary"; \
	$(MAKE) verify library="$$temporary"; \
	if test "$@" = verify-census-source; then \
		cmp census.dylib "$$temporary"; \
	else \
		chmod 644 "$$temporary"; \
		mv "$$temporary" census.dylib; \
	fi
	shasum -a 256 census.dylib

verify:
	@test "$$(wc -c < "$(library)")" -le $(max_library_bytes) || { \
		printf '%s\n' 'Native compatibility library exceeds the 160 KiB loader limit.' >&2; \
		exit 1; \
	}
	codesign --verify --strict --all-architectures "$(library)"
	@case "$$(xcrun lipo -archs "$(library)")" in \
		'arm64 x86_64'|'x86_64 arm64') ;; \
		*) exit 1 ;; \
	esac
	@test "$$(xcrun dwarfdump --uuid "$(library)" | awk '/^UUID:/{count++} END{print count}')" = 2
