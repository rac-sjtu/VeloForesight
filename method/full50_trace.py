"""Count native Full50 scheduler updates and transformer calls without changing outputs."""


class Full50Trace:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.scheduler_updates = 0
        self.forward_step_indices = []
        self._hook = None
        self._original_step = None

    def __enter__(self):
        self._original_step = self.pipeline.scheduler.step
        self._hook = self.pipeline.transformer.register_forward_pre_hook(self._count_forward)

        def counted_step(*args, **kwargs):
            result = self._original_step(*args, **kwargs)
            self.scheduler_updates += 1
            return result

        self.pipeline.scheduler.step = counted_step
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.pipeline.scheduler.step = self._original_step
        self._hook.remove()

    def _count_forward(self, _module, _inputs):
        self.forward_step_indices.append(self.scheduler_updates)

    @property
    def physical_forward_calls(self):
        return len(self.forward_step_indices)

    def verify(self, steps, forwards_per_step):
        expected_trace = [step for step in range(steps) for _ in range(forwards_per_step)]
        if self.scheduler_updates != steps or self.forward_step_indices != expected_trace:
            raise RuntimeError(
                f"Full50 executed {self.scheduler_updates} scheduler updates and "
                f"{self.physical_forward_calls} transformer calls; "
                f"expected {steps} updates with {forwards_per_step} forwards per step"
            )
