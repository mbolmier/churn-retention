-- One row per (customer, day with at least one product sale).
-- A later cancellation does not erase the purchase (D-010).
select distinct
    customer_id,
    invoice_day as purchase_day
from {{ ref('stg_transactions') }}
where not is_cancellation
