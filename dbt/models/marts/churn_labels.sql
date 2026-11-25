-- Label per (customer, cutoff): churned = no purchase day in [cutoff, cutoff + N).
-- Reads ONLY that window. Unknown (null) for the scoring date.
{%- set horizon = var('churn_horizon_days') %}

with population as (
    select * from {{ ref('int_customer_cutoffs') }}
),

window_purchases as (
    select
        pop.customer_id,
        pop.cutoff_date,
        pop.split,
        count(p.purchase_day) as n_purchase_days_in_window
    from population as pop
    left join {{ ref('int_purchase_days') }} as p
        on p.customer_id = pop.customer_id
        and p.purchase_day >= pop.cutoff_date
        and p.purchase_day < pop.cutoff_date + {{ horizon }}
    group by pop.customer_id, pop.cutoff_date, pop.split
)

select
    customer_id,
    cutoff_date,
    split,
    case when split = 'score' then null else n_purchase_days_in_window = 0 end as churned
from window_purchases
