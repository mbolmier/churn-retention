-- Leakage guard: the last purchase seen by the features is strictly before the cutoff,
-- and within the N-day activity window that defines the population.
select *
from {{ ref('customer_features') }}
where last_purchase_day >= cutoff_date
    or recency_days < 1
    or recency_days > {{ var('churn_horizon_days') }}
