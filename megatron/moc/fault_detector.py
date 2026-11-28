"""Fault detection and PLT/Dynamic-K updates for MoC-System."""

import os


class FaultDetector:
    def __init__(self, kill_switch_file=None, signal_handler=None):
        self.kill_switch_file = kill_switch_file
        self.signal_handler = signal_handler
        self._fault_index = 0

    def check(self):
        if self.kill_switch_file and os.path.exists(self.kill_switch_file):
            return True
        if self.signal_handler is not None:
            try:
                if any(self.signal_handler.signals_received()):
                    return True
            except Exception:
                pass
        return False

    def record_fault(self, args, missing_count=None, num_experts=1,
                     plt_value=None, saved_by_layer=None,
                     missing_by_layer=None, fault_index=None):
        """Record a recovery using measured routed-token counts when available.

        The legacy positional form ``record_fault(args, missing, num_experts)``
        remains supported. New callers should pass ``saved_by_layer`` so the
        PLTTracker can compute the paper's per-layer PLT from
        ``args.moc_token_accounting``.
        """
        try:
            from .recovery import apply_fault_to_plt, adjust_dynamic_k

            tracker = getattr(args, 'moc_plt_tracker', None)
            accounting = getattr(args, 'moc_token_accounting', None)
            if saved_by_layer is None:
                saved_by_layer = getattr(
                    args, 'moc_current_selection', None)
            if isinstance(saved_by_layer, (list, tuple)):
                saved_by_layer = {
                    i: list(ids) for i, ids in enumerate(saved_by_layer)
                }

            if plt_value is None:
                counts = None
                if accounting is not None:
                    # Use per-rank counts here. A fault may have removed a
                    # rank, so an all-reduce inside the fault handler could
                    # deadlock. ``snapshot_global`` is available for callers
                    # that know all ranks are alive.
                    counts = accounting.snapshot()
                if counts and saved_by_layer and tracker is not None:
                    tracker.record_from_counts(counts, saved_by_layer)
                    # Dynamic-K is driven by cumulative PLT, not one interval.
                    plt_value = tracker.plt()
                else:
                    if missing_count is None:
                        missing_count = sum(
                            len(ids) for ids in (missing_by_layer or {}).values())
                    plt_value = apply_fault_to_plt(
                        tracker, missing_count or 0, num_experts)
            plt_value = float(plt_value)
            args.moc_plt = plt_value

            if fault_index is None:
                fault_index = self._fault_index
            self._fault_index = max(self._fault_index, int(fault_index) + 1)

            dynamic_k = getattr(args, 'moc_dynamic_k_manager', None)
            history = getattr(args, 'moc_dynamic_k_history', None)
            if history is None:
                history = []
                args.moc_dynamic_k_history = history

            new_k = None
            if dynamic_k is not None:
                try:
                    new_k = dynamic_k.on_fault(
                        fault_index, cumulative_plt=plt_value)
                except Exception:
                    new_k = adjust_dynamic_k(
                        dynamic_k, plt_value, history)
            if new_k is not None:
                args.moc_pec_k = new_k
                args.moc_ksnapshot = new_k
                args.moc_kpersist = min(
                    int(getattr(args, 'moc_kpersist', 1) or 1), new_k)
                args.moc_dynamic_k_history = list(
                    getattr(dynamic_k, 'history', history))
                pec = getattr(args, 'moc_pec', None)
                if pec is not None:
                    try:
                        pec.k = new_k
                        pec.k_snapshot = new_k
                        pec.k_persist = min(
                            int(getattr(pec, 'k_persist', 1) or 1),
                            new_k)
                    except Exception:
                        pass

            if accounting is not None:
                accounting.reset()
            tc = getattr(args, 'moc_token_counter', None)
            if tc is not None and hasattr(tc, 'reset'):
                tc.reset()
            ec = getattr(args, 'moc_expert_update_counter', None)
            if ec is not None and hasattr(ec, 'reset'):
                ec.reset()
            return plt_value
        except Exception:
            return float(getattr(args, 'moc_plt', 0.0) or 0.0)
