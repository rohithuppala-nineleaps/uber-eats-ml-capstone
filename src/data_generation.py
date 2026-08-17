import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

np.random.seed(42)

DATA_DIR = "data"

N_CUSTOMERS = 5_000
N_RESTAURANTS = 500
N_DRIVERS = 1_000
N_ORDERS = 50_000


# ============================================================
# HELPER FUNCTION
# ============================================================

def create_data_directory():
    """Create the data directory if it does not exist."""
    os.makedirs(DATA_DIR, exist_ok=True)


# ============================================================
# 1. CUSTOMERS
# ============================================================

def generate_customers():

    customer_ids = [
        f"C{i:05d}"
        for i in range(1, N_CUSTOMERS + 1)
    ]

    customers = pd.DataFrame({

        "customer_id": customer_ids,

        "age": np.random.randint(
            18,
            66,
            N_CUSTOMERS
        ),

        "gender": np.random.choice(
            ["Male", "Female", "Other"],
            N_CUSTOMERS,
            p=[0.48, 0.48, 0.04]
        ),

        "city": np.random.choice(
            [
                "Hyderabad",
                "Bangalore",
                "Chennai",
                "Mumbai",
                "Delhi"
            ],
            N_CUSTOMERS
        ),

        "signup_date": pd.to_datetime(
            np.random.choice(
                pd.date_range(
                    "2023-01-01",
                    "2026-01-01"
                ),
                N_CUSTOMERS
            )
        ),

        "customer_type": np.random.choice(
            [
                "Regular",
                "Premium",
                "Occasional"
            ],
            N_CUSTOMERS,
            p=[0.60, 0.20, 0.20]
        )
    })

    customers.to_csv(
        f"{DATA_DIR}/customers.csv",
        index=False
    )

    return customers


# ============================================================
# 2. RESTAURANTS
# ============================================================

def generate_restaurants():

    restaurant_ids = [
        f"R{i:04d}"
        for i in range(1, N_RESTAURANTS + 1)
    ]

    categories = [
        "Biryani",
        "Pizza",
        "Indian",
        "Chinese",
        "Burger",
        "South Indian",
        "North Indian",
        "Desserts",
        "Fast Food",
        "Healthy"
    ]

    restaurants = pd.DataFrame({

        "restaurant_id": restaurant_ids,

        "restaurant_name": [
            f"Restaurant_{i:04d}"
            for i in range(1, N_RESTAURANTS + 1)
        ],

        "restaurant_category": np.random.choice(
            categories,
            N_RESTAURANTS
        ),

        "city": np.random.choice(
            [
                "Hyderabad",
                "Bangalore",
                "Chennai",
                "Mumbai",
                "Delhi"
            ],
            N_RESTAURANTS
        ),

        "restaurant_rating": np.round(
            np.random.uniform(
                3.0,
                5.0,
                N_RESTAURANTS
            ),
            1
        ),

        "avg_preparation_time": np.random.randint(
            10,
            46,
            N_RESTAURANTS
        )
    })

    restaurants.to_csv(
        f"{DATA_DIR}/restaurants.csv",
        index=False
    )

    return restaurants


# ============================================================
# 3. DRIVERS
# ============================================================

def generate_drivers():

    driver_ids = [
        f"D{i:05d}"
        for i in range(1, N_DRIVERS + 1)
    ]

    drivers = pd.DataFrame({

        "driver_id": driver_ids,

        "age": np.random.randint(
            21,
            56,
            N_DRIVERS
        ),

        "gender": np.random.choice(
            ["Male", "Female"],
            N_DRIVERS,
            p=[0.85, 0.15]
        ),

        "city": np.random.choice(
            [
                "Hyderabad",
                "Bangalore",
                "Chennai",
                "Mumbai",
                "Delhi"
            ],
            N_DRIVERS
        ),

        "driver_rating": np.round(
            np.random.uniform(
                3.5,
                5.0,
                N_DRIVERS
            ),
            1
        ),

        "experience_years": np.random.randint(
            1,
            11,
            N_DRIVERS
        )
    })

    drivers.to_csv(
        f"{DATA_DIR}/drivers.csv",
        index=False
    )

    return drivers


# ============================================================
# 4. ORDERS
# ============================================================

def generate_orders(
    customers,
    restaurants,
    drivers
):

    order_ids = [
        f"O{i:06d}"
        for i in range(1, N_ORDERS + 1)
    ]

    delivery_ids = [
        f"DL{i:06d}"
        for i in range(1, N_ORDERS + 1)
    ]

    # Select existing IDs from parent tables
    customer_ids = np.random.choice(
        customers["customer_id"],
        N_ORDERS
    )

    restaurant_ids = np.random.choice(
        restaurants["restaurant_id"],
        N_ORDERS
    )

    driver_ids = np.random.choice(
        drivers["driver_id"],
        N_ORDERS
    )

    # Generate timestamps
    timestamps = pd.to_datetime(
        np.random.choice(
            pd.date_range(
                "2026-01-01",
                "2026-06-30",
                freq="h"
            ),
            N_ORDERS
        )
    )

    # --------------------------------------------------------
    # Order amount
    # --------------------------------------------------------

    order_amount = np.round(
        np.random.gamma(
            shape=4,
            scale=120,
            size=N_ORDERS
        ),
        2
    )

    # --------------------------------------------------------
    # Number of items
    # --------------------------------------------------------

    number_of_items = np.random.randint(
        1,
        8,
        N_ORDERS
    )

    # --------------------------------------------------------
    # Delivery distance
    # --------------------------------------------------------

    delivery_distance = np.round(
        np.random.gamma(
            shape=2,
            scale=2,
            size=N_ORDERS
        ),
        2
    )

    # Keep distance within reasonable range
    delivery_distance = np.clip(
        delivery_distance,
        0.5,
        15
    )

    # --------------------------------------------------------
    # Weather
    # --------------------------------------------------------

    weather = np.random.choice(
        [
            "Clear",
            "Cloudy",
            "Rain",
            "Heavy Rain"
        ],
        N_ORDERS,
        p=[0.55, 0.20, 0.20, 0.05]
    )

    # --------------------------------------------------------
    # Traffic
    # --------------------------------------------------------

    traffic = np.random.choice(
        [
            "Low",
            "Medium",
            "High"
        ],
        N_ORDERS,
        p=[0.30, 0.50, 0.20]
    )

    # --------------------------------------------------------
    # Tip
    # --------------------------------------------------------

    tip_percentage = np.random.uniform(
        0.05,
        0.20,
        N_ORDERS
    )

    tip_amount = np.round(
        order_amount * tip_percentage,
        2
    )

    # --------------------------------------------------------
    # Order status
    # --------------------------------------------------------

    order_status = np.random.choice(
        [
            "Delivered",
            "Cancelled",
            "Failed"
        ],
        N_ORDERS,
        p=[0.92, 0.06, 0.02]
    )

    orders = pd.DataFrame({

        "order_id": order_ids,

        "customer_id": customer_ids,

        "restaurant_id": restaurant_ids,

        "driver_id": driver_ids,

        "delivery_id": delivery_ids,

        "order_timestamp": timestamps,

        "order_amount": order_amount,

        "number_of_items": number_of_items,

        "tip_amount": tip_amount,

        "delivery_distance_km": delivery_distance,

        "weather": weather,

        "traffic_condition": traffic,

        "order_status": order_status
    })

    orders.to_csv(
        f"{DATA_DIR}/orders.csv",
        index=False
    )

    return orders


# ============================================================
# 5. DELIVERIES
# ============================================================

def generate_deliveries(orders):

    # Traffic impact on delivery time
    traffic_effect = orders[
        "traffic_condition"
    ].map({
        "Low": 5,
        "Medium": 12,
        "High": 22
    })

    # Weather impact on delivery time
    weather_effect = orders[
        "weather"
    ].map({
        "Clear": 0,
        "Cloudy": 3,
        "Rain": 8,
        "Heavy Rain": 15
    })

    # Delivery time calculation
    delivery_time_minutes = (
        10
        + orders["delivery_distance_km"] * 5
        + traffic_effect
        + weather_effect
        + np.random.normal(
            0,
            5,
            len(orders)
        )
    )

    # Prevent negative values
    delivery_time_minutes = np.maximum(
        delivery_time_minutes,
        10
    )

    delivery_time_minutes = np.round(
        delivery_time_minutes
    ).astype(int)

    # Pickup time = order timestamp
    pickup_time = orders[
        "order_timestamp"
    ]

    # Delivery time
    delivery_time = (
        pickup_time
        + pd.to_timedelta(
            delivery_time_minutes,
            unit="m"
        )
    )

    deliveries = pd.DataFrame({

        "delivery_id": orders[
            "delivery_id"
        ],

        "order_id": orders[
            "order_id"
        ],

        "driver_id": orders[
            "driver_id"
        ],

        "pickup_time": pickup_time,

        "delivery_time": delivery_time,

        "delivery_time_minutes":
            delivery_time_minutes
    })

    deliveries.to_csv(
        f"{DATA_DIR}/deliveries.csv",
        index=False
    )

    return deliveries


# ============================================================
# 6. REVIEWS
# ============================================================

def generate_reviews(orders):

    # Only delivered orders receive reviews
    delivered_orders = orders[
        orders["order_status"] == "Delivered"
    ].copy()

    n_reviews = len(delivered_orders)

    review_ids = [
        f"RV{i:06d}"
        for i in range(1, n_reviews + 1)
    ]

    # Generate ratings
    ratings = np.random.choice(
        [1, 2, 3, 4, 5],
        n_reviews,
        p=[0.04, 0.06, 0.10, 0.30, 0.50]
    )

    positive_reviews = [
        "Excellent food and quick delivery",
        "Loved the food",
        "Food was fresh and delicious",
        "Great service",
        "Amazing experience",
        "Very fast delivery",
        "Really enjoyed the meal",
        "Highly recommended"
    ]

    neutral_reviews = [
        "Food was okay",
        "Average experience",
        "The food was decent",
        "Nothing special",
        "Delivery was acceptable"
    ]

    negative_reviews = [
        "Food arrived late",
        "Food was cold",
        "Very slow delivery",
        "Order was delayed",
        "Terrible experience",
        "Bad service",
        "Food quality was poor",
        "Not satisfied with the order"
    ]

    review_text = []

    for rating in ratings:

        if rating >= 4:
            review_text.append(
                np.random.choice(
                    positive_reviews
                )
            )

        elif rating == 3:
            review_text.append(
                np.random.choice(
                    neutral_reviews
                )
            )

        else:
            review_text.append(
                np.random.choice(
                    negative_reviews
                )
            )

    reviews = pd.DataFrame({

        "review_id": review_ids,

        "order_id": delivered_orders[
            "order_id"
        ].values,

        "customer_id": delivered_orders[
            "customer_id"
        ].values,

        "rating": ratings,

        "review_text": review_text
    })

    reviews.to_csv(
        f"{DATA_DIR}/reviews.csv",
        index=False
    )

    return reviews


# ============================================================
# 7. PAYMENTS
# ============================================================

def generate_payments(orders):

    payment_ids = [
        f"P{i:06d}"
        for i in range(1, N_ORDERS + 1)
    ]

    payment_methods = np.random.choice(
        [
            "UPI",
            "Credit Card",
            "Debit Card",
            "Wallet",
            "Cash"
        ],
        N_ORDERS,
        p=[0.45, 0.25, 0.15, 0.10, 0.05]
    )

    payment_status = np.random.choice(
        [
            "Successful",
            "Failed",
            "Refunded"
        ],
        N_ORDERS,
        p=[0.94, 0.03, 0.03]
    )

    payments = pd.DataFrame({

        "payment_id": payment_ids,

        "order_id": orders[
            "order_id"
        ],

        "payment_method": payment_methods,

        "payment_status": payment_status
    })

    payments.to_csv(
        f"{DATA_DIR}/payments.csv",
        index=False
    )

    return payments


# ============================================================
# VALIDATION
# ============================================================

def validate_data(
    customers,
    restaurants,
    drivers,
    orders,
    deliveries,
    reviews,
    payments
):

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    datasets = {
        "Customers": customers,
        "Restaurants": restaurants,
        "Drivers": drivers,
        "Orders": orders,
        "Deliveries": deliveries,
        "Reviews": reviews,
        "Payments": payments
    }

    for name, df in datasets.items():

        print(
            f"{name:<15} "
            f"Rows: {len(df):>6} "
            f"Columns: {len(df.columns):>3}"
        )

    # --------------------------------------------------------
    # Duplicate checks
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DUPLICATE PRIMARY KEY CHECK")
    print("=" * 60)

    primary_keys = {
        "Customers": (
            customers,
            "customer_id"
        ),
        "Restaurants": (
            restaurants,
            "restaurant_id"
        ),
        "Drivers": (
            drivers,
            "driver_id"
        ),
        "Orders": (
            orders,
            "order_id"
        ),
        "Deliveries": (
            deliveries,
            "delivery_id"
        ),
        "Reviews": (
            reviews,
            "review_id"
        ),
        "Payments": (
            payments,
            "payment_id"
        )
    }

    for name, (df, column) in primary_keys.items():

        duplicates = df[column].duplicated().sum()

        print(
            f"{name:<15}: {duplicates} duplicates"
        )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("MISSING VALUE CHECK")
    print("=" * 60)

    for name, df in datasets.items():

        missing = df.isnull().sum().sum()

        print(
            f"{name:<15}: {missing} missing values"
        )

    # --------------------------------------------------------
    # Foreign key checks
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FOREIGN KEY CHECK")
    print("=" * 60)

    checks = {

        "Orders → Customers":
            orders["customer_id"].isin(
                customers["customer_id"]
            ).all(),

        "Orders → Restaurants":
            orders["restaurant_id"].isin(
                restaurants["restaurant_id"]
            ).all(),

        "Orders → Drivers":
            orders["driver_id"].isin(
                drivers["driver_id"]
            ).all(),

        "Orders → Deliveries":
            orders["delivery_id"].isin(
                deliveries["delivery_id"]
            ).all(),

        "Deliveries → Orders":
            deliveries["order_id"].isin(
                orders["order_id"]
            ).all(),

        "Reviews → Orders":
            reviews["order_id"].isin(
                orders["order_id"]
            ).all(),

        "Reviews → Customers":
            reviews["customer_id"].isin(
                customers["customer_id"]
            ).all(),

        "Payments → Orders":
            payments["order_id"].isin(
                orders["order_id"]
            ).all()
    }

    for relationship, result in checks.items():

        print(
            f"{relationship:<25}: {result}"
        )

    # --------------------------------------------------------
    # Sample data
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("SAMPLE CUSTOMERS")
    print("=" * 60)

    print(
        customers.head()
    )

    print("\n" + "=" * 60)
    print("SAMPLE ORDERS")
    print("=" * 60)

    print(
        orders.head()
    )

    print("\n" + "=" * 60)
    print("SAMPLE REVIEWS")
    print("=" * 60)

    print(
        reviews.head()
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("UBER EATS SYNTHETIC DATA GENERATION")
    print("=" * 60)

    create_data_directory()

    print("\nGenerating Customers...")
    customers = generate_customers()

    print("Generating Restaurants...")
    restaurants = generate_restaurants()

    print("Generating Drivers...")
    drivers = generate_drivers()

    print("Generating Orders...")
    orders = generate_orders(
        customers,
        restaurants,
        drivers
    )

    print("Generating Deliveries...")
    deliveries = generate_deliveries(
        orders
    )

    print("Generating Reviews...")
    reviews = generate_reviews(
        orders
    )

    print("Generating Payments...")
    payments = generate_payments(
        orders
    )

    validate_data(
        customers,
        restaurants,
        drivers,
        orders,
        deliveries,
        reviews,
        payments
    )

    print("\n" + "=" * 60)
    print("DATA GENERATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nFiles created inside data/:")

    for file in os.listdir(DATA_DIR):
        print(f"  ✓ {file}")


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()