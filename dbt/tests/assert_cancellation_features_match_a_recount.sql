-- Leakage guard on the real data (D-027): the cancellation features equal a recount over
-- product and Manual cancellation lines with explicit window bounds [cutoff - 180, cutoff).
-- A line from the label window, or any later date, would make the features larger.
with cancellations as (
    select customer_id, invoice, invoice_day, line_amount
    from {{ ref('stg_transactions') }}
    where is_cancellation
    union all
    select customer_id, invoice, invoice_day, line_amount
    from {{ ref('stg_manual_cancellations') }}
),

recount as (
    select
        f.customer_id,
        f.cutoff_date,
        count(distinct c.invoice) as n_cancelled_invoices,
        coalesce(-sum(c.line_amount), 0) as cancelled_amount
    from {{ ref('customer_features') }} as f
    left join cancellations as c
        on c.customer_id = f.customer_id
        and c.invoice_day >= f.cutoff_date - 180
        and c.invoice_day < f.cutoff_date
    group by f.customer_id, f.cutoff_date
)

select
    r.customer_id,
    r.cutoff_date,
    r.n_cancelled_invoices,
    f.n_cancelled_invoices_180d,
    r.cancelled_amount,
    f.cancelled_amount_180d
from recount as r
inner join {{ ref('customer_features') }} as f using (customer_id, cutoff_date)
where r.n_cancelled_invoices != f.n_cancelled_invoices_180d
    or abs(r.cancelled_amount - f.cancelled_amount_180d) > 1e-6
