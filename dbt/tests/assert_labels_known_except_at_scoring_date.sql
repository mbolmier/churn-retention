select *
from {{ ref('churn_labels') }}
where (split = 'score' and churned is not null)
    or (split != 'score' and churned is null)
