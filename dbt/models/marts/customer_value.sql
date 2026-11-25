-- Value of keeping a customer, per (customer, cutoff), for the business gain curve (D-021).
-- NOT a model feature. Net revenue over the 90 days before the cutoff (same window as
-- sales_90d): product sales, minus product cancellations, minus Manual cancellation
-- lines, all dated in the window. Floored at 0: an order bought before the window and
-- cancelled inside it must not make the value negative.
with population as (
    select customer_id, cutoff_date from {{ ref('int_customer_cutoffs') }}
),

lines as (
    select customer_id, invoice_day, line_amount, is_cancellation, false as is_manual
    from {{ ref('stg_transactions') }}
    union all
    select customer_id, invoice_day, line_amount, true as is_cancellation, true as is_manual
    from {{ ref('stg_manual_cancellations') }}
),

windowed as (
    select
        pop.customer_id,
        pop.cutoff_date,
        coalesce(sum(l.line_amount) filter (where not l.is_cancellation), 0) as gross_sales_90d,
        coalesce(-sum(l.line_amount) filter (where l.is_cancellation and not l.is_manual), 0)
            as product_cancellations_90d,
        coalesce(-sum(l.line_amount) filter (where l.is_manual), 0) as manual_cancellations_90d
    from population as pop
    left join lines as l
        on l.customer_id = pop.customer_id
        and l.invoice_day < pop.cutoff_date  -- strictly before the cutoff
        and l.invoice_day >= pop.cutoff_date - 90
    group by pop.customer_id, pop.cutoff_date
)

select
    *,
    greatest(gross_sales_90d - product_cancellations_90d - manual_cancellations_90d, 0)
        as net_sales_90d
from windowed
