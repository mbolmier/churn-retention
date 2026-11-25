-- Model-ready table: features joined with labels. Training code reads only this table.
select
    f.*,
    l.churned
from {{ ref('customer_features') }} as f
inner join {{ ref('churn_labels') }} as l
    on l.customer_id = f.customer_id
    and l.cutoff_date = f.cutoff_date
