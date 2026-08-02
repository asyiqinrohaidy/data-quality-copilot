# Shipment Field Validation Rules

## Rule 1.1 — Weight must be positive
Every shipment record must have a `weight_kg` value strictly greater than 0.
A weight of 0kg almost always indicates the weight was never recorded at
intake, rather than a genuinely weightless shipment. Records with zero or
missing weight should be flagged for manual re-verification before the
shipment is processed further downstream.

## Rule 1.2 — Quantity must be non-negative
The `quantity` field represents the number of units in a shipment and must
never be negative. A negative quantity usually indicates a data entry error,
most commonly a sign error introduced during a returns/refund adjustment
that was applied to the wrong field. Negative quantities should never be
allowed to flow into downstream billing or inventory systems, since they
will silently corrupt stock counts.

## Rule 1.3 — Destination country must be present
Every shipment record must have a non-null `destination_country`. A missing
destination makes the record unroutable and typically indicates the record
was created before the customer's delivery details were finalized. Records
missing a destination should be held rather than processed.

## Rule 1.4 — Unit price must fall within a plausible range
`unit_price_usd` should fall within a plausible commercial range for the
goods being shipped (typically between $0.10 and $2,000 per unit for
standard freight). Prices far outside this range — extremely close to zero,
or in the thousands — usually indicate either a currency/decimal entry
error (e.g. cents entered as dollars) or a corrupted upstream feed, rather
than a genuinely priced item.

## Rule 1.5 — Price-to-weight ratio should match typical freight density
Unlike Rules 1.1-1.4, this is not a fixed-threshold check — there is no
single number that separates a valid record from an invalid one, since
weight and price are each individually plausible on their own. What makes
a record unusual here is the *combination*: a very light item priced as
if it were extremely valuable (e.g. under 2kg priced above $800/unit), or
a very heavy item priced as if nearly worthless (e.g. over 80kg priced
under $2/unit), is inconsistent with typical freight density for standard
shipments. This is the kind of anomaly a statistical/ML detector is
better suited to catch than a hand-written threshold rule, since "typical"
depends on the relationship between two fields at once, not either field
in isolation.
