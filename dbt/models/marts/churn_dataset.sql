-- Model-ready table: features joined with labels. Training code reads only this table.
-- net_sales_90d is the business value used by the gain curve (D-021), not a feature.
select
    f.*,
    v.net_sales_90d,
    l.churned
from {{ ref('customer_features') }} as f
inner join {{ ref('churn_labels') }} as l
    on l.customer_id = f.customer_id
    and l.cutoff_date = f.cutoff_date
inner join {{ ref('customer_value') }} as v
    on v.customer_id = f.customer_id
    and v.cutoff_date = f.cutoff_date
