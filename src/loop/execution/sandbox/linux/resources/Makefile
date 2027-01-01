.PHONY: verify verify-source verify-toolchain rebuild rebuild-workspace-view rebuild-link-check

architectures := amd64 arm64
target_amd64 := x86_64
target_arm64 := aarch64
zig_version := 0.15.2
cflags := -std=c17 -Wall -Wextra -Werror -fstack-protector-strong

views := $(addprefix workspace_view/view-,$(architectures))
link_checks := $(addprefix link_check/link-check-,$(addsuffix .so,$(architectures)))
artifacts := $(views) $(link_checks)

verify:
	@set -eu; \
	for artifact in $(artifacts); do \
		case "$$artifact" in \
			*-amd64|*-amd64.so) machine='x86-64' ;; \
			*-arm64|*-arm64.so) machine='ARM aarch64' ;; \
			*) printf 'Unexpected Linux artifact name %s\n' "$$artifact" >&2; exit 1 ;; \
		esac; \
		case "$$artifact" in \
			*.so) kind='shared object'; linkage='dynamically linked' ;; \
			*) kind='executable'; linkage='statically linked'; \
			   if ! test -x "$$artifact"; then printf '%s is not executable\n' "$$artifact" >&2; exit 1; fi ;; \
		esac; \
		description=$$(LC_ALL=C file -b "$$artifact"); \
		case "$$description" in \
			"ELF 64-bit LSB $$kind, $$machine,"*"$$linkage, stripped") ;; \
			*) printf 'Unexpected Linux artifact %s (%s)\n' "$$artifact" "$$description" >&2; exit 1 ;; \
		esac; \
	done
	@shasum -a 256 $(artifacts)

rebuild verify-source: selected := $(artifacts)
rebuild-workspace-view: selected := $(views)
rebuild-link-check: selected := $(link_checks)
verify-source: verify-toolchain

verify-toolchain:
	@set -eu; \
	version=$$(zig version); \
	test "$$version" = "$(zig_version)" || { \
		printf 'Linux helper source verification requires Zig %s (found %s).\n' \
			"$(zig_version)" "$$version" >&2; \
		exit 1; \
	}

rebuild rebuild-workspace-view rebuild-link-check verify-source:
	@set -eu; \
	stage=$$(mktemp -d .loop-native.XXXXXXXX); \
	trap 'rm -rf -- "$$stage"' EXIT; \
	$(MAKE) stage="$$stage" $(addprefix "$$stage"/,$(selected)); \
	$(MAKE) verify artifacts="$(addprefix $$stage/,$(selected))"; \
	for artifact in $(selected); do \
		if test "$@" = verify-source; then \
			cmp "$$artifact" "$$stage/$$artifact"; \
		else \
			mv -f "$$stage/$$artifact" "$$artifact"; \
		fi; \
	done

ifneq ($(stage),)
libfuse_archive := workspace_view/libfuse-3.18.3.tar.gz
libfuse_sha256 := bcd19582c5e30f7fe45dd86a5540e998590aa01903afc7ebcbeea6c8ac5421ee

$(stage)/workspace_view/view-%:
	@set -eu; \
	work="$(abspath $@).libfuse"; \
	printf '%s  %s\n' "$(libfuse_sha256)" "$(libfuse_archive)" | shasum -a 256 -c; \
	mkdir -p "$$work/fuse"; \
	tar -xf "$(libfuse_archive)" -C "$$work/fuse" --strip-components=1; \
	(cd "$$work/fuse" && patch -p1 < "$(CURDIR)/workspace_view/libfuse-cache-timeout.patch"); \
	printf '%s\n' '[binaries]' \
		"c = ['zig', 'cc', '-target', '$(target_$*)-linux-musl', '-Wno-gnu-folding-constant']" \
		"ar = ['zig', 'ar']" '[host_machine]' "system = 'linux'" \
		"cpu_family = '$(target_$*)'" "cpu = '$(target_$*)'" "endian = 'little'" \
		> "$$work/cross.ini"; \
	meson setup "$$work/build" "$$work/fuse" --cross-file "$$work/cross.ini" \
		--buildtype=release -Ddefault_library=static -Dexamples=false -Dtests=false \
		-Dutils=false -Duseroot=false -Denable-io-uring=false -Dinitscriptdir='' \
		-Dudevrulesdir=/tmp
# Let Ninja use its own scheduler for the libfuse build.
	env -u MAKEFLAGS meson compile -C "$@.libfuse/build"
	zig cc -target $(target_$*)-linux-musl $(cflags) -O2 -DSYS_fchmodat2=452 \
		-I "$@.libfuse/fuse/include" -I "$@.libfuse/build" \
		"$(CURDIR)/workspace_view/view.c" "$(CURDIR)/workspace_view/dispatch.c" \
		"$(CURDIR)/workspace_view/audit.c" \
		"$@.libfuse/build/lib/libfuse3.a" -pthread -ldl -static -s -o "$@"
	chmod 755 "$@"

$(stage)/link_check/link-check-%.so:
	mkdir -p "$(@D)"
	cd link_check && zig cc -target $(target_$*)-linux-gnu.2.28 $(cflags) -O3 \
		-fPIC -shared -Wl,-z,relro,-z,now,-z,noexecstack -s check.c -o "$(abspath $@)"
	chmod 644 "$@"
endif
