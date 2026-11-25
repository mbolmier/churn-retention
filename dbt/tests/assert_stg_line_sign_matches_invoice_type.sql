-- Sales have a positive quantity, cancellations a negative one, every price is positive.
select *
from {{ ref('stg_transactions') }}
where price <= 0
    or (is_cancellation and quantity >= 0)
    or (not is_cancellation and quantity <= 0)
