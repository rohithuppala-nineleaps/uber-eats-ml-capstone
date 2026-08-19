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
import random

# -----------------------------
# POSITIVE REVIEW COMPONENTS
# -----------------------------

positive_openings = [
    "Really enjoyed",
    "Absolutely loved",
    "Very happy with",
    "Had a great experience with",
    "Really liked",
    "Was impressed by",
    "Thoroughly enjoyed",
    "Very satisfied with",
    "Had a wonderful experience with",
    "Was pleasantly surprised by"
]

positive_food = [
    "the delicious food",
    "the fresh meal",
    "the tasty dishes",
    "the excellent food",
    "the flavorful meal",
    "the perfectly prepared food",
    "the quality of the food",
    "the well-prepared meal",
    "the tasty order",
    "the delicious dishes"
]

positive_service = [
    "the service was excellent",
    "the staff were very helpful",
    "the service was quick",
    "the staff were friendly",
    "the restaurant handled everything well",
    "the service was impressive",
    "the staff were professional",
    "the restaurant provided great service"
]

positive_delivery = [
    "the delivery was on time",
    "my order arrived quickly",
    "the order arrived earlier than expected",
    "the delivery was smooth",
    "everything arrived fresh",
    "the delivery was faster than expected",
    "my order arrived without any issues",
    "the food arrived promptly"
]


# -----------------------------
# NEUTRAL REVIEW COMPONENTS
# -----------------------------

neutral_openings = [
    "The food was",
    "The meal was",
    "The overall experience was",
    "My order was",
    "The restaurant experience was",
    "The service was",
    "The food quality was",
    "The delivery experience was"
]

neutral_food = [
    "decent",
    "okay",
    "acceptable",
    "average",
    "fair",
    "reasonable",
    "satisfactory"
]

neutral_endings = [
    "but nothing special",
    "although it could have been better",
    "and I had no major complaints",
    "but it did not stand out",
    "although the experience was fairly ordinary",
    "and the overall experience was average",
    "but there was nothing particularly impressive",
    "although some improvements would help"
]


# -----------------------------
# NEGATIVE REVIEW COMPONENTS
# -----------------------------

negative_openings = [
    "I was disappointed with",
    "I was unhappy with",
    "Very disappointed by",
    "Had a poor experience with",
    "I did not enjoy",
    "I was not satisfied with",
    "The experience with",
    "I had a bad experience with",
    "I was frustrated with"
]

negative_food = [
    "the food",
    "the meal",
    "the quality of the food",
    "the dishes",
    "my order",
    "the restaurant's food"
]

negative_problems = [
    "because it arrived cold",
    "because the food was not fresh",
    "because the order was incorrect",
    "because the meal was poorly prepared",
    "because the food lacked flavor",
    "because the order took too long",
    "because the quality was poor",
    "because the food was disappointing",
    "because some items were missing"
]

negative_service = [
    "the service was very slow",
    "the staff were unhelpful",
    "the service was disappointing",
    "the delivery was extremely late",
    "my order was delayed",
    "the staff were not responsive",
    "the delivery experience was poor",
    "the restaurant took too long to respond"
]
def generate_positive_review():

    choice = random.randint(1, 5)

    if choice == 1:
        return (
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_food)}."
        )

    elif choice == 2:
        return (
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_food)} and "
            f"{random.choice(positive_service)}."
        )

    elif choice == 3:
        return (
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_food)} and "
            f"{random.choice(positive_delivery)}."
        )

    elif choice == 4:
        return (
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_food)}, "
            f"{random.choice(positive_service)}, and "
            f"{random.choice(positive_delivery)}."
        )

    else:
        return (
            f"{random.choice(positive_service)} and "
            f"{random.choice(positive_delivery)}. "
            f"{random.choice(positive_openings)} "
            f"{random.choice(positive_food)}."
        )


def generate_neutral_review():

    return (
        f"{random.choice(neutral_openings)} "
        f"{random.choice(neutral_food)}, "
        f"{random.choice(neutral_endings)}."
    )


def generate_negative_review():

    choice = random.randint(1, 4)

    if choice == 1:
        return (
            f"{random.choice(negative_openings)} "
            f"{random.choice(negative_food)} "
            f"{random.choice(negative_problems)}."
        )

    elif choice == 2:
        return (
            f"{random.choice(negative_openings)} "
            f"{random.choice(negative_food)} because "
            f"{random.choice(negative_service)}."
        )

    elif choice == 3:
        return (
            f"{random.choice(negative_openings)} "
            f"{random.choice(negative_food)} "
            f"{random.choice(negative_problems)}, and "
            f"{random.choice(negative_service)}."
        )

    else:
        return (
            f"{random.choice(negative_service)}. "
            f"{random.choice(negative_openings)} "
            f"{random.choice(negative_food)}."
        )


def generate_reviews(orders):

    review_rows = []

    for i in range(len(orders)):

        # -----------------------------
        # Generate sentiment
        # -----------------------------
        sentiment = random.choices(
            ["Positive", "Neutral", "Negative"],
            weights=[0.80, 0.10, 0.10]
        )[0]

        # -----------------------------
        # Generate review text
        # -----------------------------
        if sentiment == "Positive":

            review_text = generate_positive_review()

        elif sentiment == "Neutral":

            review_text = generate_neutral_review()

        else:

            review_text = generate_negative_review()

        # -----------------------------
        # Generate rating
        # -----------------------------
        if sentiment == "Positive":

            rating = random.randint(4, 5)

        elif sentiment == "Neutral":

            rating = random.randint(3, 4)

        else:

            rating = random.randint(1, 2)

        # -----------------------------
        # Get existing order
        # -----------------------------
        order = orders.iloc[i]

        # -----------------------------
        # Store review
        # -----------------------------
        review_rows.append({
            "review_id": i + 1,
            "order_id": order["order_id"],
            "customer_id": order["customer_id"],
            "rating": rating,
            "review_text": review_text,
            "sentiment": sentiment
        })

    # Convert list to DataFrame AFTER loop
    reviews_df = pd.DataFrame(review_rows)

    # Save reviews
    reviews_df.to_csv(
        f"{DATA_DIR}/reviews.csv",
        index=False
    )

    return reviews_df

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