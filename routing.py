"""North Carolina hubs, county seats, and A* delivery routing."""


import heapq
import math
from dataclasses import dataclass


# Approximate county-seat coordinates: (longitude, latitude).
# Used to place counties and to build a road graph. Not survey-grade.
COUNTY_SEATS = {
    "Alamance": (-79.445, 36.073), "Alexander": (-81.179, 35.921),
    "Alleghany": (-81.129, 36.494), "Anson": (-80.113, 34.974),
    "Ashe": (-81.474, 36.415), "Avery": (-81.923, 36.106),
    "Beaufort": (-77.052, 35.546), "Bertie": (-76.970, 36.062),
    "Bladen": (-78.608, 34.620), "Brunswick": (-78.140, 34.008),
    "Buncombe": (-82.551, 35.595), "Burke": (-81.690, 35.745),
    "Cabarrus": (-80.579, 35.409), "Caldwell": (-81.539, 35.915),
    "Camden": (-76.163, 36.339), "Carteret": (-76.732, 34.720),
    "Caswell": (-79.336, 36.403), "Catawba": (-81.341, 35.733),
    "Chatham": (-79.178, 35.723), "Cherokee": (-83.937, 35.080),
    "Chowan": (-76.608, 36.058), "Clay": (-83.818, 35.053),
    "Cleveland": (-81.535, 35.292), "Columbus": (-78.640, 34.319),
    "Craven": (-77.044, 35.108), "Cumberland": (-78.878, 35.053),
    "Currituck": (-76.015, 36.408), "Dare": (-75.676, 35.908),
    "Davidson": (-80.253, 35.824), "Davie": (-80.552, 35.926),
    "Duplin": (-77.937, 34.941), "Durham": (-78.899, 36.000),
    "Edgecombe": (-77.791, 35.897), "Forsyth": (-80.244, 36.100),
    "Franklin": (-78.301, 36.099), "Gaston": (-81.187, 35.262),
    "Gates": (-76.753, 36.420), "Graham": (-83.808, 35.351),
    "Granville": (-78.587, 36.311), "Greene": (-77.676, 35.453),
    "Guilford": (-79.792, 36.073), "Halifax": (-77.590, 36.330),
    "Harnett": (-78.809, 35.377), "Haywood": (-82.986, 35.495),
    "Henderson": (-82.461, 35.318), "Hertford": (-76.996, 36.361),
    "Hoke": (-79.198, 34.980), "Hyde": (-76.163, 35.543),
    "Iredell": (-80.887, 35.786), "Jackson": (-83.178, 35.374),
    "Johnston": (-78.339, 35.514), "Jones": (-77.356, 35.017),
    "Lee": (-79.181, 35.476), "Lenoir": (-77.581, 35.262),
    "Lincoln": (-81.255, 35.475), "McDowell": (-81.930, 35.682),
    "Macon": (-83.382, 35.182), "Madison": (-82.705, 35.826),
    "Martin": (-77.073, 35.852), "Mecklenburg": (-80.843, 35.227),
    "Mitchell": (-82.163, 36.014), "Montgomery": (-79.770, 35.358),
    "Moore": (-79.469, 35.180), "Nash": (-77.991, 35.972),
    "New Hanover": (-77.945, 34.226), "Northampton": (-77.396, 36.410),
    "Onslow": (-77.430, 34.754), "Orange": (-79.096, 35.910),
    "Pamlico": (-76.770, 35.149), "Pasquotank": (-76.251, 36.302),
    "Pender": (-77.916, 34.449), "Perquimans": (-76.409, 36.179),
    "Person": (-78.973, 36.403), "Pitt": (-77.366, 35.613),
    "Polk": (-82.239, 35.230), "Randolph": (-79.799, 35.708),
    "Richmond": (-79.766, 35.007), "Robeson": (-79.008, 34.627),
    "Rockingham": (-79.772, 36.396), "Rowan": (-80.474, 35.669),
    "Rutherford": (-81.957, 35.369), "Sampson": (-78.324, 35.000),
    "Scotland": (-79.462, 34.786), "Stanly": (-80.200, 35.350),
    "Stokes": (-80.232, 36.407), "Surry": (-80.607, 36.496),
    "Swain": (-83.448, 35.453), "Transylvania": (-82.734, 35.234),
    "Tyrrell": (-76.172, 35.917), "Union": (-80.550, 35.007),
    "Vance": (-78.403, 36.365), "Wake": (-78.639, 35.780),
    "Warren": (-78.110, 36.397), "Washington": (-76.615, 35.837),
    "Watauga": (-81.675, 36.217), "Wayne": (-77.993, 35.385),
    "Wilkes": (-81.151, 36.156), "Wilson": (-77.916, 35.721),
    "Yadkin": (-80.659, 36.132), "Yancey": (-82.307, 35.915),
}


# Real Feeding America member warehouses used as supply hubs.
HUBS = {
    "Mills River": (-82.566, 35.389),   # MANNA FoodBank
    "Charlotte": (-80.832, 35.245),     # Second Harvest Metrolina
    "Winston-Salem": (-80.229, 36.069), # Second Harvest Northwest NC
    "Raleigh": (-78.606, 35.810),       # Food Bank CENC headquarters
    "Greenville": (-77.366, 35.590),    # Food Bank CENC Greenville
    "Wilmington": (-77.944, 34.236),    # Food Bank CENC Wilmington
}




def haversine_miles(a, b) -> float:
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    dlon, dlat = lon2 - lon1, lat2 - lat1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))




@dataclass
class Route:
    hub: str
    path: list[str]
    miles: float




class RoadNetwork:
    def __init__(self, county_names: list[str]):
        self.nodes = {}
        for name in county_names:
            key = name.replace(" County", "")
            if key not in COUNTY_SEATS:
                raise KeyError(f"No coordinates for {name}")
            self.nodes[name] = COUNTY_SEATS[key]
        self.nodes.update(HUBS)
        self.base_edges = {node: [] for node in self.nodes}
        self._connect()


    def _add(self, a, b, factor=1.0):
        miles = haversine_miles(self.nodes[a], self.nodes[b]) * factor
        self.base_edges[a].append((b, miles))
        self.base_edges[b].append((a, miles))


    def _connect(self):
        hubs = list(HUBS)
        for i, a in enumerate(hubs):
            for b in hubs[i + 1:]:
                self._add(a, b, 1.15)
        counties = [n for n in self.nodes if n not in HUBS]
        for county in counties:
            nearest = sorted(
                (n for n in self.nodes if n != county),
                key=lambda n: haversine_miles(self.nodes[county], self.nodes[n]),
            )
            for neighbor in nearest[:4]:
                self._add(county, neighbor, 1.25)


    def astar(self, start: str, goal: str, eastern_closure: bool = False) -> Route:
        frontier = [(0.0, 0.0, start)]
        came = {start: None}
        best = {start: 0.0}
        while frontier:
            _, cost, node = heapq.heappop(frontier)
            if node == goal:
                path = []
                while node is not None:
                    path.append(node)
                    node = came[node]
                path.reverse()
                return Route(start, path, cost)
            if cost > best.get(node, math.inf):
                continue
            for nxt, miles in self.base_edges[node]:
                lon, _ = self.nodes[nxt]
                penalty = 4.0 if eastern_closure and lon > -78.2 else 1.0
                trial = cost + miles * penalty
                if trial < best.get(nxt, math.inf):
                    best[nxt] = trial
                    came[nxt] = node
                    estimate = trial + haversine_miles(self.nodes[nxt], self.nodes[goal])
                    heapq.heappush(frontier, (estimate, trial, nxt))
        return Route(start, [start, goal], 999.0)


    def best_route(self, county: str, eastern_closure: bool = False) -> Route:
        return min(
            (self.astar(hub, county, eastern_closure) for hub in HUBS),
            key=lambda route: route.miles,
        )


    def nearest_hub_route(self, county: str) -> Route:
        hub = min(HUBS, key=lambda name: haversine_miles(HUBS[name], self.nodes[county]))
        miles = haversine_miles(HUBS[hub], self.nodes[county])
        return Route(hub, [hub, county], miles)




