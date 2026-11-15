# LayerPager design notes

Living document. Update as decisions are made; link the issue that made each one.

## Open decisions
- [x] How the pager hooks into llama.cpp: **LD_PRELOAD shim** on `mmap` of the
      .gguf, no llama.cpp changes (#13, see "Hooking into llama.cpp" below)
- [ ] How the pager learns "model is now at layer i": first fault in layer i's
      byte range, or an explicit hook in the llama.cpp layer loop
- [ ] O_DIRECT alignment: read buffer and offsets must be aligned to the
      logical block size; layer edges usually aren't
- [ ] Prefetch depth (1 vs 2) as a function of the memory limit

## Fault path
1. Model thread touches a missing page in the registered region
2. Handler thread reads the uffd message, finds the layer for that address
3. If the page is already being prefetched, wait for it; else read it now
4. UFFDIO_COPY into place (or UFFDIO_CONTINUE / ZEROPAGE if we change modes)

## Prefetch and eviction
- Entering layer i: queue layer i+1 (and i+2 if budget allows)
- Evict layer i-1 with MADV_DONTNEED
- Embeddings / output tensors: decide pin vs. page
- Wrap around at the last layer back to layer 0 for the next token

## Hooking into llama.cpp (#13)
**Decision: an `LD_PRELOAD` shim (`build/liblayerpager.so`), with no changes
to llama.cpp.**

Here is everything llama.cpp does with the model file, traced with
`build/mmap_trace.so` (`src/tools/mmap_trace.c`) on `llama-completion` with
the baseline 1 arguments:

```
posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)
mmap(NULL, 2104932768, PROT_READ, MAP_SHARED|MAP_POPULATE, fd, 0)   the whole file
posix_madvise([0, 2104932768), POSIX_MADV_WILLNEED)
munmap([0, 5955584))           end of loading: the header, rounded inward to whole pages
  ... prompt and 32 tokens: no calls at all ...
munmap([5955584, 2104932768))  teardown: the rest
```

llama.cpp reads the header with `fread` into its own buffers, never through
the mapping. During generation it reads weights only with ordinary loads from
the mapping, so the shim has very little to handle:
- **`mmap` of the GGUF file:** call `lp_open()` and return its region instead.
  The file is matched by the device and inode of `$LP_MODEL`, so symlinked
  paths still match. Drop `MAP_POPULATE`, which would fault in the whole file.
  Every other `mmap` goes straight to libc.
- **`madvise`/`posix_madvise` on the region from llama.cpp:** return 0 and do
  nothing, because the pager decides what is resident.
- **`munmap` inside the region:** first make the pager stop using that range
  (no copies in flight, no more prefetch into it), then unmap it. The munmap
  that covers the rest of the region acts as `lp_close()`.
- **`posix_fadvise` on llama.cpp's fd:** pass it through. The pager reads
  through its own `O_DIRECT` fd.

Why not patch llama.cpp's loader instead:
- **Fairness:** the shim runs exactly the same `llama-completion` binary and
  arguments as baseline 1, plus environment variables. Only the paging changes
  between configs, which is the comparison we want.
- **No fork:** there is no fork of the submodule to maintain and rebuild.
- **The hook isn't needed:** the one thing a patch would add is an explicit
  "now at layer i" hook. #18 plans a tripwire page on each layer's
  `attn_norm.weight` instead, which needs no hook. If the tripwire doesn't
  work, llama.cpp's per-tensor `cb_eval` callback or a small patch can still be
  added then.

Constraints this puts on the pager (#14, #15):
- **User-mode-only userfaultfd.** `vm.unprivileged_userfaultfd` is 0 and
  `/dev/userfaultfd` is root-only, so the pager uses `UFFD_USER_MODE_ONLY`,
  which works without sudo (#2). If the kernel touches a missing page in the
  region (for example, a `read()` syscall into it), the fault is not sent to
  us, and the syscall fails with `EFAULT` instead. llama.cpp never does this
  (see the trace). The pager itself must never `read()` into the region:
  it reads into a buffer and then uses `UFFDIO_COPY`.
- **Same size and offsets as the file.** The region covers the whole file and
  region offset = file offset, because llama.cpp computes tensor pointers as
  base + file offset.
- **`--load-mode mmap`.** The layerpager config must pass it, as baseline 1
  does. `none`, `mlock` and `dio` read the weights into llama.cpp's own memory
  instead of mapping the file, so there would be nothing to page. `mmap+mlock`
  would try to lock the region and fault all of it in. The default `auto` maps
  too, but stating `mmap` keeps every config's arguments identical.
- **Dynamically linked calls only.** The shim only sees calls that go through
  the dynamic linker. That holds here: libllama and libggml are shared
  libraries, and the trace caught every call.

Run command for the `layerpager` config (the environment variable names get
settled in #14):

```
LD_PRELOAD=$PWD/build/liblayerpager.so LP_MODEL=models/<model>.gguf LP_MAP=results/layer_map_<model>.csv \
  third_party/llama.cpp/build/bin/llama-completion <baseline 1 arguments>
```
