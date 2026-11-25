-- Scored population (D-010): customers with at least one purchase in the N days
-- before the cutoff. Uses purchases strictly before the cutoff only.
{%- set horizon = var('churn_horizon_days') %}

select distinct
    p.customer_id,
    c.cutoff_date,
    c.split
from {{ ref('int_cutoffs') }} as c
inner join {{ ref('int_purchase_days') }} as p
    on p.purchase_day >= c.cutoff_date - {{ horizon }}
    and p.purchase_day < c.cutoff_date
