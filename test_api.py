import requests
import random
import time

# The URL of your local FastAPI server
API_URL = "http://127.0.0.1:8000/predict"

def simulate_live_trading_feed():
    print("Simulating live market data feed...\n")
    
    # We simulate sending 3 different market scenarios to the API automatically
    for i in range(1, 4):
        # Generate some realistic randomized market data
        live_payload = {
            "oil_rolling_vol_5d": round(random.uniform(0.010, 0.040), 4),
            "usd_return_3d": round(random.uniform(-0.03, 0.03), 4),
            "ovx_momentum": round(random.uniform(0.85, 1.25), 2)
        }
        
        print(f"Scenario {i} - Sending Data: {live_payload}")
        
        # This is where the magic happens: sending the POST request automatically
        response = requests.post(API_URL, json=live_payload)
        
        # Print the API's response
        if response.status_code == 200:
            result = response.json()
            print(f"API Response -> Risk Level: {result['risk_level']} (Prob: {result['probability_of_high_vol']})\n")
        else:
            print(f"Error: {response.text}\n")
            
        time.sleep(1) # Pause for 1 second between requests

if __name__ == "__main__":
    simulate_live_trading_feed()