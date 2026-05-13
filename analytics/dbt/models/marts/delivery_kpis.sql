with delivery_orders as (
    select *
    from {{ ref('stg_delivery_orders') }}
)

select
    count(*) as total_orders,
    avg(delivery_time) as avg_delivery_time,
    avg(case when cancellation = 1 then 1 else 0 end) as cancellation_rate,
    avg(customer_satisfaction) as avg_customer_satisfaction,
    avg(case when customer_satisfaction < 3 then 1 else 0 end) as low_satisfaction_rate
from delivery_orders
