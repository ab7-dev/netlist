"""
export_utils.py
Team Contract & Final JSON Schema Exporter matching the exact user specification:
{
  "components": [
    {
      "id": "V1",
      "type": "ac_voltage_source",
      "label": "AC Voltage Source",
      "bbox": [100, 150, 160, 250],
      "confidence": 0.94,
      "pins": [
        { "name": "p1", "position": [130, 150] },
        { "name": "p2", "position": [130, 250] }
      ]
    }
  ],
  "nets": [
    {
      "id": "NET1",
      "connections": [ "V1.p1", "D1.p1" ]
    }
  ]
}
"""

PREFIX_MAP = {
    "ac voltage source": "V",
    "dc voltage source": "V",
    "voltage source": "V",
    "battery": "E",
    "resistor": "R",
    "capacitor": "C",
    "diode": "D",
    "led": "D",
    "inductor": "L",
    "switch": "SW",
    "ne555": "U",
    "arduino": "U",
    "transistor": "Q",
    "bjt": "Q",
    "fet": "Q",
    "ground": "GND",
    "integrated circuit": "U"
}


def assign_unique_ids(components):
    """
    Assigns clean, unique reference IDs (V1, D1, C1, R1, E, U1, SW1) based on component type and OCR labels.
    """
    counters = {}
    for comp in components:
        ctype = comp["type"].lower()
        
        prefix = "U"
        for key, val in PREFIX_MAP.items():
            if key in ctype:
                prefix = val
                break
                
        # If ID already set from OCR or previous step, preserve it
        if "id" in comp and comp["id"] and not comp["id"].startswith(comp["type"]):
            continue
            
        counters[prefix] = counters.get(prefix, 0) + 1
        comp["id"] = f"{prefix}{counters[prefix]}"
            
    return components


def build_final_json(components, nets):
    """
    Formats detected components and electrical nets into the required JSON structure.
    """
    assign_unique_ids(components)
    
    formatted_components = []
    for comp in components:
        comp_obj = {
            "id": comp["id"],
            "type": comp["type"].lower().replace(" ", "_"),
            "label": comp.get("label", comp["type"].title()),
            "bbox": [int(v) for v in comp["bbox"]],
            "confidence": round(float(comp.get("confidence", 0.9)), 2),
            "pins": []
        }
        
        for p in comp.get("pins", []):
            comp_obj["pins"].append({
                "name": p["name"],
                "position": [int(p["position"][0]), int(p["position"][1])]
            })
            
        formatted_components.append(comp_obj)
        
    return {
        "components": formatted_components,
        "nets": nets
    }


def build_export_json(dets, nets=None):
    return build_final_json(dets, nets or [])
