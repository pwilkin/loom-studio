# Loom starter emitters

Adapted from [loom-fun/loom-skills, revision f9849344](https://github.com/loom-fun/loom-skills/tree/f98493445fd37f8757c7d62a94949aff24d9a711/skills/loom-port-llm/starter).
See LICENSE for the MIT notices. This subset runs locally and emits one
kernel at a time. The source coordinates in generation.py refer to that
upstream revision.

- formats.py holds the weight block sizes.
- gen_llm.py includes row_bytes, matrix-vector helpers and kernels, and
  live_skip_kernel (upstream lines 82–88, 687–1170 and 1601–1643).
- gen_gemm.py includes the three tile emitters (lines 1–870) and the
  padding and traversal rewrites (1144–1176).
- gen_gdn.py takes an explicit settings map for each generation.
- gen_flash2.py and gen_flash2s.py wrap the LLM text emitters in functions
  taking a configuration and returning source.

Studio passes parameters directly to these functions. They do not execute
model scripts, change process environment variables or write to the model.
The adapter in ../generation.py validates inputs and compares the output
with the selected kernel. Use tests/test_generation.py to check changes
against the original package.
