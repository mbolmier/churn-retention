-- Monthly cutoffs and their role (D-011), plus the scoring date used by the demo.
-- Same rule as churn.eda.cutoff_budget: a label window [cutoff, cutoff + N) must end
-- before the cutoff of the next role (train -> validation -> test).
{%- set horizon = var('churn_horizon_days') %}

with month_starts as (
    -- Last candidate: its label window must end within the observed data.
    select cast(generate_series as date) as cutoff_date
    from generate_series(
        cast(date '{{ var("first_cutoff") }}' as timestamp),
        cast(date '{{ var("data_end_date") }}' + 1 - {{ horizon }} as timestamp),
        interval 1 month
    )
),

roles as (
    select
        max(cutoff_date) as test_cutoff,
        max(cutoff_date) filter (
            where cutoff_date + {{ horizon }} <= (select max(cutoff_date) from month_starts)
        ) as validation_cutoff
    from month_starts
),

assigned as (
    select
        m.cutoff_date,
        case
            when m.cutoff_date = r.test_cutoff then 'test'
            when m.cutoff_date = r.validation_cutoff then 'validation'
            when m.cutoff_date + {{ horizon }} <= r.validation_cutoff then 'train'
        end as split
    from month_starts as m
    cross join roles as r
)

-- Cutoffs between roles (label window overlapping the next role) are dropped.
select cutoff_date, split from assigned where split is not null
union all
-- Scoring date: day after the last transaction, features only, no label.
select date '{{ var("data_end_date") }}' + 1 as cutoff_date, 'score' as split
