select invoice, stock_code, description, quantity, invoice_date, price, customer_id, country,
    count(*) as copies
from {{ ref('stg_transactions') }}
group by all
having count(*) > 1
