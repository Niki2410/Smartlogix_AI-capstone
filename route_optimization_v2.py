

import os
from math import radians, sin, cos, sqrt, atan2
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

load_dotenv()

# Database setup using SQLAlchemy
DB_USER = os.getenv("RDS_USER")
DB_PASSWORD = os.getenv("RDS_PASSWORD")
DB_HOST = os.getenv("RDS_HOST")
DB_PORT = os.getenv("RDS_PORT", "5432")
DB_NAME = os.getenv("RDS_DB_NAME")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# ---------- CONFIG ----------
DEPOT_LAT, DEPOT_LON = 9.9252, 78.1198  # Madurai Central Hub
DRONE_MAX_RANGE_KM = 50       # Distance constraint per vehicle round trip
NUM_VEHICLES = 4              # Active drone fleet
DRONE_BASE_CAPACITY_KG = 30   # Default payload threshold per drone


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def load_sample_orders(n=5):
    """Pull local orders near depot or generate realistic test stops."""
    try:
        engine = create_engine(DATABASE_URL)
        query = f"""
            SELECT order_id, destination_lat, destination_lon, package_weight
            FROM orders
            WHERE destination_lat BETWEEN {DEPOT_LAT - 0.05} AND {DEPOT_LAT + 0.05}
              AND destination_lon BETWEEN {DEPOT_LON - 0.05} AND {DEPOT_LON + 0.05}
              AND package_weight IS NOT NULL
            ORDER BY order_date DESC
            LIMIT {n}
        """
        df = pd.read_sql(query, engine)
    except Exception:
        df = pd.DataFrame()

    if len(df) < 2:
        print("⚠️ Few or no orders found near depot in DB. Generating local test stops...")
        np.random.seed(42)
        mock_data = {
            "order_id": [f"ORD_LOCAL_{i+1:03d}" for i in range(n)],
            "destination_lat": DEPOT_LAT + np.random.uniform(-0.02, 0.02, n),
            "destination_lon": DEPOT_LON + np.random.uniform(-0.02, 0.02, n),
            "package_weight": np.random.uniform(2.0, 10.0, n),
        }
        df = pd.DataFrame(mock_data)

    return df


def build_distance_matrix(locations):
    n = len(locations)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = haversine_km(
                    locations[i][0], locations[i][1], locations[j][0], locations[j][1]
                )
    return matrix


def solve_vrp(orders_df):
    locations = [(DEPOT_LAT, DEPOT_LON)] + list(
        zip(orders_df["destination_lat"], orders_df["destination_lon"])
    )
    weights_kg = [0] + orders_df["package_weight"].round(2).tolist()
    
    # Calculate vehicle capacity based on the heaviest single item
    max_single_package = max(weights_kg)
    vehicle_capacity_kg = max(DRONE_BASE_CAPACITY_KG, max_single_package + 5)
    vehicle_capacities = [vehicle_capacity_kg] * NUM_VEHICLES

    demands_g = [int(w * 1000) for w in weights_kg]
    distance_matrix = build_distance_matrix(locations)
    distance_matrix_m = [[int(cell * 1000) for cell in row] for row in distance_matrix]

    manager = pywrapcp.RoutingIndexManager(len(locations), NUM_VEHICLES, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = int(manager.IndexToNode(from_index))
        to_node = int(manager.IndexToNode(to_index))
        return int(distance_matrix_m[from_node][to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # 1. Distance / Battery Constraint
    routing.AddDimension(
        transit_callback_index,
        0,
        int(DRONE_MAX_RANGE_KM * 1000),
        True,
        "Distance",
    )

    # 2. Payload / Capacity Constraint
    def demand_callback(from_index):
        node = int(manager.IndexToNode(from_index))
        return int(demands_g[node])

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        [int(cap * 1000) for cap in vehicle_capacities],
        True,
        "Payload",
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.time_limit.FromSeconds(10)

    solution = routing.SolveWithParameters(search_parameters)
    return manager, routing, solution, orders_df, locations, vehicle_capacities


def print_solution(manager, routing, solution, orders_df, vehicle_capacities):
    if not solution:
        print("No feasible solution found.")
        return

    total_distance_km = 0
    for vehicle_id in range(NUM_VEHICLES):
        index = routing.Start(vehicle_id)
        route_km = 0
        route_load_kg = 0
        plan_output = f"\nRoute for vehicle {vehicle_id}:\n"
        
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            plan_output += "  Unused (no stops assigned)\n"
            print(plan_output)
            continue

        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            if node_index == 0:
                plan_output += "  Depot (Madurai Central Hub)\n"
            else:
                order_id = orders_df.iloc[node_index - 1]["order_id"]
                weight = orders_df.iloc[node_index - 1]["package_weight"]
                route_load_kg += weight
                plan_output += f"  -> Order {order_id} ({weight:.2f} kg)\n"
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_km += routing.GetArcCostForVehicle(previous_index, index, vehicle_id) / 1000

        plan_output += "  Depot (return)\n"
        plan_output += f"  Total distance: {route_km:.2f} km | Total payload: {route_load_kg:.2f} kg\n"
        print(plan_output)
        total_distance_km += route_km

    print(f"\nTotal distance across all vehicles: {total_distance_km:.2f} km")
    print(f"Battery range constraint: {DRONE_MAX_RANGE_KM} km per vehicle")
    print(f"Payload capacity constraint: {vehicle_capacities[0]:.2f} kg per vehicle")


def main():
    print("Loading sample orders from RDS via SQLAlchemy...")
    orders_df = load_sample_orders(n=5)
    print(f"Loaded {len(orders_df)} orders for route optimization demo.\n")

    manager, routing, solution, orders_df, locations, vehicle_capacities = solve_vrp(orders_df)
    print_solution(manager, routing, solution, orders_df, vehicle_capacities)


if __name__ == "__main__":
    main()