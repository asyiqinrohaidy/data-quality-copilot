# Triage Procedure for Flagged Records

## Step 1 — Confirm the anomaly is not a false positive
Before escalating a flagged record, confirm the flagged field genuinely
violates one of the documented rules (Rules 1.1-2.3), rather than being an
unusual but valid edge case. For example, a very heavy shipment is not
automatically an anomaly if the customer is a known bulk freight client —
context matters, not just the raw number.

## Step 2 — Classify the likely root cause
Match the anomaly to the most likely root cause category:
- Intake data entry error (manual mistake at the point of order creation)
- System integration error (mismatched data between two source systems)
- Legitimate outlier (unusual but valid business case)

## Step 3 — Route based on root cause
- Data entry errors should be routed back to the originating team for
  correction at the source, not silently patched downstream.
- System integration errors should be logged and escalated to the
  platform/integration team, since they likely affect more than one record.
- Legitimate outliers should be explicitly annotated as reviewed and valid,
  so they are not repeatedly re-flagged in future audits.

## Step 4 — Never silently discard a flagged record
A record that fails validation should never be silently dropped from
downstream reporting. Even confirmed data errors should remain visible in
an exceptions log, since deleting them can distort volume-based metrics
(e.g. total shipments processed) even when the underlying values were bad.
