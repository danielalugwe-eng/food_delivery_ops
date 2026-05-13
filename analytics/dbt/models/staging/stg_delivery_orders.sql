with source_data as (
    select *
    from {{ source('raw', 'food_delivery_analytics_cleaned') }}
)

select
    *
from source_data
