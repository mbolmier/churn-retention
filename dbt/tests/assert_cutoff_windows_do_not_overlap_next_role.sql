-- Leakage guard: every label window [cutoff, cutoff + N) ends before the next role's cutoff.
{%- set horizon = var('churn_horizon_days') %}
with roles as (
    select
        max(cutoff_date) filter (where split = 'validation') as validation_cutoff,
        max(cutoff_date) filter (where split = 'test') as test_cutoff
    from {{ ref('int_cutoffs') }}
)
select c.cutoff_date, c.split
from {{ ref('int_cutoffs') }} as c
cross join roles as r
where (c.split = 'train' and c.cutoff_date + {{ horizon }} > r.validation_cutoff)
    or (c.split = 'validation' and c.cutoff_date + {{ horizon }} > r.test_cutoff)
    or (c.split = 'test' and c.cutoff_date + {{ horizon }} > date '{{ var("data_end_date") }}' + 1)
