-- The cancellation features read the same lines as the customer value (D-027): product AND
-- Manual cancellations. Over 90 days, the cancellations the value subtracts are part of the
-- 180-day cancelled amount, and a cancelled amount comes with at least one cancelled invoice.
select
    v.customer_id,
    v.cutoff_date,
    v.product_cancellations_90d,
    v.manual_cancellations_90d,
    f.cancelled_amount_180d,
    f.n_cancelled_invoices_180d
from {{ ref('customer_value') }} as v
inner join {{ ref('customer_features') }} as f using (customer_id, cutoff_date)
where v.product_cancellations_90d + v.manual_cancellations_90d > f.cancelled_amount_180d + 1e-6
    or (f.cancelled_amount_180d > 0 and f.n_cancelled_invoices_180d = 0)
