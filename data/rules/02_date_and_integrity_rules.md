# Date Logic and Referential Integrity Rules

## Rule 2.1 — Delivery date must not precede order date
A shipment's `delivery_date` must always be on or after its `order_date`.
A delivery date earlier than the order date is logically impossible and
almost always indicates one of two root causes: a date field was entered
in the wrong format (e.g. day/month swapped), or the two dates were pulled
from different, unsynchronized source systems. This rule should be checked
before any downstream transit-time or SLA analytics are calculated, since
an impossible date range will silently distort transit-time averages.

## Rule 2.2 — Shipment ID must be unique
Every `shipment_id` must be unique across the dataset. A duplicate shipment
ID typically indicates either a retry/resubmission bug in the intake system
that created a second record instead of updating the first, or a manual
re-entry error. Duplicate IDs should never be merged automatically — they
should be flagged for a human to determine which record (if either) is
authoritative, since silently keeping one and discarding the other risks
losing real shipment data.

## Rule 2.3 — Total value must equal quantity times unit price
The `total_value_usd` field must equal `quantity * unit_price_usd` within a
small rounding tolerance. A mismatch beyond that tolerance indicates the
total was calculated from a different, possibly stale value for quantity
or unit price — for example, a price update was applied to the unit price
field but the previously calculated total was never recalculated. This is
one of the more subtle data quality issues, since each individual field can
look perfectly plausible in isolation.
