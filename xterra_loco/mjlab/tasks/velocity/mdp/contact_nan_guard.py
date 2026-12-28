"""Stop a contact solver blow-up from turning a wheel's force reading into NaN.

On rough ground the contact solver occasionally blows up for a moment, and the force
reading of one wheel can come back NaN while the robot's state is still finite. One
such reading in one env stops training, because the critic observes these forces.

A reading like that says nothing about the real force, so it becomes zero. Importing
this module applies the fix to every contact sensor, which covers all rewards and
observations. ``bad_root_state`` ends the episode if the blow-up reaches the state.
"""

from __future__ import annotations

import torch

from mjlab.sensor.contact_sensor import ContactSensor

if not getattr(ContactSensor._extract_sensor_data, "_xt_finite_guard", False):
    _original_extract = ContactSensor._extract_sensor_data

    def _extract_finite_sensor_data(self: ContactSensor, _original=_original_extract):
        data = _original(self)
        if data.force is not None:
            invalid = ~torch.isfinite(data.force).all(dim=-1)
            # Counts invalid READS (one per substep update and per data access),
            # not control steps; only its growth matters for the metric.
            count = invalid.sum(dim=1)
            self.xt_invalid_force_count = getattr(self, "xt_invalid_force_count", torch.zeros_like(count)) + count
            data.force = torch.nan_to_num(data.force, nan=0.0, posinf=0.0, neginf=0.0)
        return data

    _extract_finite_sensor_data._xt_finite_guard = True
    ContactSensor._extract_sensor_data = _extract_finite_sensor_data
