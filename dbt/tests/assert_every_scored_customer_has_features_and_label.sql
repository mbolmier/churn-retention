select pop.customer_id, pop.cutoff_date
from {{ ref('int_customer_cutoffs') }} as pop
left join {{ ref('churn_dataset') }} as d
    on d.customer_id = pop.customer_id
    and d.cutoff_date = pop.cutoff_date
where d.customer_id is null
