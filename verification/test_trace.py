"""The profiler must classify the operation before its backend or wrapper."""

from itertools import product
from unittest import TestCase, main

from summarize_trace import family


class Classification(TestCase):
    def test_attention_takes_precedence_over_library_names(self):
        operations = ("fmha_cutlassF", "pytorch_flash::flash_bwd", "PyTorchMemEffAttention")
        for name, library in product(operations, ("cutlass::arch", "bf16gemm", "cublas")):
            with self.subTest(name=name, library=library):
                self.assertEqual(family(f"void {name}<{library}>()"), "attention")

    def test_kernel_and_reduction_are_counted_separately(self):
        self.assertEqual(family("cublasLt::splitKreduce_kernel<32,16>"), "split_k")
        self.assertEqual(family("cutlass::Kernel2<bf16gemm>"), "gemm")

    def test_indexing_and_copy_have_an_elementwise_wrapper(self):
        for op, label in (("direct_copy_kernel", "copy/cast"), ("index_kernel", "index"),
                          ("BinaryFunctor", "pointwise")):
            self.assertEqual(family(f"elementwise_kernel<{op}>"), label)


if __name__ == "__main__":
    main()
