"""Generate reproducible, relational synthetic AgroVision datasets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
SEED = 20261108
RNG = np.random.default_rng(SEED)
DATA_TYPE = "synthetic"

ADMIN_SOURCE = ROOT / "data" / "real" / "india_admin"
REGIONS = {
    "North": {"Chandigarh", "Delhi", "Haryana", "Himachal Pradesh", "Jammu and Kashmir", "Ladakh", "Punjab", "Rajasthan", "Uttar Pradesh", "Uttarakhand"},
    "South": {"Andhra Pradesh", "Karnataka", "Kerala", "Lakshadweep", "Puducherry", "Tamil Nadu", "Telangana"},
    "East": {"Bihar", "Jharkhand", "Odisha", "West Bengal"},
    "West": {"Goa", "Gujarat", "Maharashtra", "Dadra and Nagar Haveli and Daman and Diu"},
    "Central": {"Chhattisgarh", "Madhya Pradesh"},
    "Northeast": {"Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Sikkim", "Tripura"},
    "Islands": {"Andaman and Nicobar Islands"},
}

def canonical_state(name):
    aliases = {"Andaman And Nicobar Islands": "Andaman and Nicobar Islands", "Jammu And Kashmir": "Jammu and Kashmir", "The Dadra And Nagar Haveli And Daman And Diu": "Dadra and Nagar Haveli and Daman and Diu"}
    return aliases.get(name, name)

def load_india_admin():
    states = json.loads((ADMIN_SOURCE / "states.json").read_text(encoding="utf-8"))
    districts = json.loads((ADMIN_SOURCE / "districts.json").read_text(encoding="utf-8"))
    subdistricts = json.loads((ADMIN_SOURCE / "subdistricts.json").read_text(encoding="utf-8"))
    region_by_state = {state: region for region, members in REGIONS.items() for state in members}
    state_by_code = {s["code"]: canonical_state(s["name"]) for s in states}
    district_index = {d["code"]: d for d in districts}
    state_rows = [dict(unit_type="state", state=canonical_state(s["name"]), state_code=s["code"], district="", district_code="", location="", location_code="", region=region_by_state.get(canonical_state(s["name"]), "Other"), data_type="administrative_reference") for s in states]
    district_rows = []
    for d in districts:
        state = canonical_state(d["stateName"])
        district_rows.append(dict(unit_type="district", state=state, state_code=d["stateCode"], district=d["name"], district_code=d["code"], location="", location_code="", region=region_by_state.get(state, "Other"), data_type="administrative_reference"))
    location_rows = []
    for loc in subdistricts:
        parent = district_index.get(loc["districtCode"])
        if not parent:
            continue
        state = canonical_state(loc["stateName"])
        location_rows.append(dict(unit_type="location", state=state, state_code=loc["stateCode"], district=loc["districtName"], district_code=loc["districtCode"], location=loc["name"], location_code=loc["code"], region=region_by_state.get(state, "Other"), data_type="administrative_reference"))
    return state_rows, district_rows, location_rows

STATES = {
"Andhra Pradesh":"AP|South", "Arunachal Pradesh":"AR|Northeast", "Assam":"AS|Northeast", "Bihar":"BR|East", "Chhattisgarh":"CG|Central", "Goa":"GA|West", "Gujarat":"GJ|West", "Haryana":"HR|North", "Himachal Pradesh":"HP|North", "Jharkhand":"JH|East", "Karnataka":"KA|South", "Kerala":"KL|South", "Madhya Pradesh":"MP|Central", "Maharashtra":"MH|West", "Manipur":"MN|Northeast", "Meghalaya":"ML|Northeast", "Mizoram":"MZ|Northeast", "Nagaland":"NL|Northeast", "Odisha":"OD|East", "Punjab":"PB|North", "Rajasthan":"RJ|North", "Sikkim":"SK|Northeast", "Tamil Nadu":"TN|South", "Telangana":"TS|South", "Tripura":"TR|Northeast", "Uttar Pradesh":"UP|North", "Uttarakhand":"UK|North", "West Bengal":"WB|East", "Andaman and Nicobar Islands":"AN|Islands", "Chandigarh":"CH|North", "Dadra and Nagar Haveli and Daman and Diu":"DN|West", "Delhi":"DL|North", "Jammu and Kashmir":"JK|North", "Ladakh":"LA|North", "Lakshadweep":"LD|Islands", "Puducherry":"PY|South"}
DISTRICTS = {
"Andhra Pradesh":"Anantapur|Guntur|Krishna|Kurnool|Prakasam|East Godavari|Visakhapatnam|Tirupati", "Arunachal Pradesh":"Tawang|West Kameng|Papum Pare|East Siang|Lohit|Changlang", "Assam":"Kamrup|Dibrugarh|Jorhat|Cachar|Nagaon|Sonitpur|Barpeta", "Bihar":"Patna|Gaya|Muzaffarpur|Darbhanga|Purnia|Bhagalpur|Nalanda", "Chhattisgarh":"Raipur|Bilaspur|Durg|Bastar|Surguja|Rajnandgaon", "Goa":"North Goa|South Goa", "Gujarat":"Ahmedabad|Rajkot|Surat|Vadodara|Kutch|Junagadh|Banaskantha", "Haryana":"Hisar|Karnal|Rohtak|Ambala|Sirsa|Gurugram", "Himachal Pradesh":"Kangra|Mandi|Shimla|Kullu|Solan|Chamba", "Jharkhand":"Ranchi|Dhanbad|Hazaribagh|Palamu|East Singhbhum|Deoghar", "Karnataka":"Bengaluru Rural|Mysuru|Belagavi|Dharwad|Mandya|Raichur|Tumakuru", "Kerala":"Thiruvananthapuram|Ernakulam|Thrissur|Kozhikode|Palakkad|Wayanad", "Madhya Pradesh":"Bhopal|Indore|Ujjain|Gwalior|Jabalpur|Sagar|Chhindwara", "Maharashtra":"Pune|Nashik|Nagpur|Solapur|Kolhapur|Aurangabad|Amravati", "Manipur":"Imphal West|Imphal East|Bishnupur|Thoubal", "Meghalaya":"East Khasi Hills|West Garo Hills|Ri Bhoi|Jaintia Hills", "Mizoram":"Aizawl|Lunglei|Champhai|Kolasib", "Nagaland":"Kohima|Dimapur|Mokokchung|Tuensang", "Odisha":"Cuttack|Puri|Ganjam|Sambalpur|Kalahandi|Balasore", "Punjab":"Ludhiana|Amritsar|Patiala|Bathinda|Jalandhar|Ferozepur", "Rajasthan":"Jaipur|Jodhpur|Udaipur|Kota|Bikaner|Sri Ganganagar|Ajmer", "Sikkim":"Gangtok|Namchi|Mangan|Gyalshing", "Tamil Nadu":"Coimbatore|Thanjavur|Salem|Madurai|Erode|Tirunelveli", "Telangana":"Hyderabad|Warangal|Karimnagar|Nalgonda|Nizamabad|Khammam", "Tripura":"West Tripura|South Tripura|Dhalai|North Tripura", "Uttar Pradesh":"Lucknow|Agra|Varanasi|Kanpur Nagar|Prayagraj|Bareilly|Gorakhpur|Meerut", "Uttarakhand":"Dehradun|Haridwar|Nainital|Udham Singh Nagar|Almora", "West Bengal":"Kolkata|Nadia|Murshidabad|Bardhaman|Hooghly|Darjeeling|Bankura", "Andaman and Nicobar Islands":"South Andaman|North and Middle Andaman|Nicobar", "Chandigarh":"Chandigarh", "Dadra and Nagar Haveli and Daman and Diu":"Dadra and Nagar Haveli|Daman|Diu", "Delhi":"New Delhi|North West Delhi|South Delhi|West Delhi", "Jammu and Kashmir":"Jammu|Srinagar|Anantnag|Baramulla|Udhampur", "Ladakh":"Leh|Kargil", "Lakshadweep":"Lakshadweep", "Puducherry":"Puducherry|Karaikal|Mahe|Yanam"}
CROPS = [
('Rice','Cereal','Kharif',120,'clay loam',20,35,1200,'tropical',4,2.0,5.0),('Wheat','Cereal','Rabi',125,'loam',10,25,450,'subtropical',4,2.0,5.5),('Maize','Cereal','Kharif',100,'loam',18,32,650,'tropical',4,2.0,6.0),('Cotton','Fibre','Kharif',160,'black',21,35,700,'semi-arid',5,1.0,3.0),('Sugarcane','Cash crop','Annual',300,'loam',20,35,1600,'tropical',5,60,120),('Soybean','Oilseed','Kharif',105,'black',20,30,650,'subtropical',4,1.0,2.5),('Groundnut','Oilseed','Kharif',115,'sandy loam',20,30,500,'semi-arid',4,1.0,3.0),('Potato','Vegetable','Rabi',100,'sandy loam',15,25,500,'temperate',4,20,35),('Tomato','Vegetable','All year',110,'loam',18,30,600,'tropical',5,20,45),('Onion','Vegetable','Rabi',120,'loam',13,25,500,'semi-arid',4,15,25),('Chickpea','Pulse','Rabi',110,'sandy loam',15,25,350,'semi-arid',4,0.8,1.8),('Mustard','Oilseed','Rabi',115,'loam',10,25,400,'semi-arid',4,1.0,2.5),('Bajra','Cereal','Kharif',90,'sandy',25,35,350,'arid',4,1.0,2.2),('Jowar','Cereal','Kharif',105,'black',20,32,450,'semi-arid',4,1.0,2.5),('Turmeric','Spice','Kharif',240,'loam',20,30,1200,'tropical',5,20,35),('Chilli','Spice','All year',150,'loam',20,30,700,'tropical',5,8,18),('Mango','Fruit','Annual',240,'loam',24,35,900,'tropical',5,8,15),('Banana','Fruit','Annual',300,'loam',20,35,1800,'tropical',5,30,60),('Grapes','Fruit','Annual',180,'sandy loam',15,35,600,'subtropical',5,20,35),('Pomegranate','Fruit','Annual',180,'sandy loam',20,35,500,'semi-arid',5,10,20),('Lentil','Pulse','Rabi',110,'loam',15,25,350,'subtropical',4,0.8,1.8),('Green gram','Pulse','Kharif',70,'sandy loam',25,35,500,'tropical',4,0.6,1.5),('Barley','Cereal','Rabi',120,'loam',12,25,400,'temperate',4,2,4),('Sunflower','Oilseed','All year',100,'loam',18,30,500,'semi-arid',4,1.2,2.5),('Sesame','Oilseed','Kharif',90,'sandy loam',25,35,450,'tropical',4,0.4,0.9),('Coconut','Plantation','Annual',365,'sandy loam',22,32,1500,'tropical',5,8,15),('Apple','Fruit','Annual',210,'loam',8,24,1000,'temperate',5,10,25),('Jute','Fibre','Kharif',130,'alluvial',24,35,1400,'humid',4,20,35),('Tea','Plantation','Annual',365,'acidic loam',18,30,1800,'humid',5,10,20),('Coffee','Plantation','Annual',300,'loam',18,28,1500,'humid',5,8,18)]
STAGES = ['Establishment','Vegetative','Flowering','Harvest']

def save(name, rows):
    df = pd.DataFrame(rows)
    if 'data_type' not in df: df['data_type'] = DATA_TYPE
    df.to_csv(OUT / name, index=False)
    return df

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    state_rows, district_rows, location_rows = load_india_admin()
    admin_rows = state_rows + district_rows + location_rows
    pd.DataFrame(admin_rows).to_csv(OUT / 'indian_administrative_units.csv', index=False)
    loc=[dict(state=r['state'],state_code=r['state_code'],district=r['district'],district_id=r['district_code'],region=r['region'],coverage='official administrative reference; agricultural metrics are district-level synthetic examples',data_type='administrative_reference') for r in district_rows]
    locdf=save('indian_locations.csv',loc)
    cropdf=save('crop_information.csv',[dict(crop_id=f'C{i+1:03}',crop_name=c[0],category=c[1],growing_season=c[2],duration_days=c[3],preferred_soil=c[4],temp_min_c=c[5],temp_max_c=c[6],water_requirement_mm=c[7],suitable_climate=c[8],growth_stage_count=c[9],yield_min_t_ha=c[10],yield_max_t_ha=c[11]) for i,c in enumerate(CROPS)])
    locs=locdf.to_dict('records'); names=[c[0] for c in CROPS]
    # Bounded categorical values preserve useful coverage while producing deterministic, nonduplicated composite keys.
    prod=[]
    for i in range(50000):
        l=locs[i%len(locs)]; c=CROPS[(i//len(locs))%len(CROPS)]; year=2018+(i//(len(locs)*len(CROPS)))%8; season=c[2] if c[2]!='All year' else ['Kharif','Rabi','Zaid'][i%3]
        area=round(float(RNG.uniform(5,500)),3); productivity=round(float(RNG.uniform(c[10],c[11])),3); production=round(area*productivity,3)
        prod.append(dict(state=l['state'],district=l['district'],district_id=l['district_id'],crop=c[0],season=season,year=year,area_ha=area,production_t=production,productivity_t_ha=productivity,yield_t_ha=productivity,record_id=f'PR{i:06}',data_type=DATA_TYPE))
    save('crop_production.csv',prod)
    weather=[]
    for i in range(20000):
        l=locs[i%len(locs)]; m=i%12+1; seasonal=np.sin((m-3)*np.pi/6); temp=float(np.clip(27+7*seasonal+RNG.normal(0,3),4,44)); rain=float(max(0,(110+115*np.sin((m-4)*np.pi/6)+RNG.normal(0,55))*(1 if l['region'] not in ('North','West') else .72))); hum=float(np.clip(58+rain*.12+RNG.normal(0,10),18,100)); cat='Rainy' if rain>100 else 'Humid' if hum>75 else 'Dry' if rain<20 else 'Clear'
        weather.append(dict(weather_id=f'W{i:06}',state=l['state'],district=l['district'],month=m,year=2024-(i//(len(locs)*12))%3,temperature_c=round(temp,1),humidity_pct=round(hum,1),rainfall_mm=round(rain,1),wind_speed_kmh=round(float(RNG.uniform(2,28)),1),weather_category=cat,data_type=DATA_TYPE))
    save('weather_data.csv',weather)
    soils=[]
    soiltypes=['alluvial','black','red','laterite','sandy','loam','mountain','saline']
    for i in range(10000):
        l=locs[i%len(locs)]; st=soiltypes[(i*3)%len(soiltypes)]; soils.append(dict(soil_id=f'S{i:05}',state=l['state'],district=l['district'],soil_type=st,ph=round(float(RNG.uniform(5.2,8.2)),2),nitrogen_kg_ha=round(float(RNG.uniform(80,280)),1),phosphorus_kg_ha=round(float(RNG.uniform(15,90)),1),potassium_kg_ha=round(float(RNG.uniform(60,320)),1),organic_carbon_pct=round(float(RNG.uniform(.25,1.4)),2),soil_moisture_pct=round(float(RNG.uniform(10,45)),1),data_type=DATA_TYPE))
    save('soil_information.csv',soils)
    rec=[]
    for i in range(12000):
        c=CROPS[i%len(CROPS)]; temp=float(RNG.uniform(c[5],c[6])); rh=float(RNG.uniform(45,90)); ph=float(RNG.uniform(5.5,7.8)); rainfall=float(RNG.uniform(c[7]*.55,c[7]*1.3)); st=c[4]; rec.append(dict(recommendation_id=f'RC{i:05}',N=round(float(RNG.uniform(40,250)),1),P=round(float(RNG.uniform(10,100)),1),K=round(float(RNG.uniform(30,300)),1),temperature_c=round(temp,1),humidity_pct=round(rh,1),ph=round(ph,2),rainfall_mm=round(rainfall,1),soil_type=st,crop=c[0],data_type=DATA_TYPE))
    save('crop_recommendation.csv',rec)
    irrig=[]; fert=[]; growth=[]
    for c in CROPS:
      for stage_i,stage in enumerate(STAGES):
        fraction=[.18,.32,.30,.20][stage_i]; irrig.append(dict(crop=c[0],growth_stage=stage,temperature_c=round((c[5]+c[6])/2,1),humidity_pct=65,rainfall_mm=round(c[7]*fraction/2,1),soil_moisture_pct=24,water_requirement_mm=round(c[7]*fraction,1),irrigation_interval_days=max(2,round(15-fraction*18)),recommendation='Irrigate if root-zone moisture is below target; adjust for rainfall.',data_type=DATA_TYPE))
        fert.append(dict(crop=c[0],growth_stage=stage,soil_type=c[4],N_kg_ha=round(100+stage_i*12,1),P_kg_ha=round(45+stage_i*2,1),K_kg_ha=round(65+stage_i*10,1),fertilizer_name=['Compost + balanced NPK','Urea and DAP (soil-test guided)','Potash and micronutrients (as needed)','No routine dose; replenish after harvest'][stage_i],dosage_kg_ha=round(120+stage_i*15,1),application_information='Indicative only; use a local soil test and label directions.',data_type=DATA_TYPE))
        start=round(c[3]*stage_i/4); end=round(c[3]*(stage_i+1)/4); growth.append(dict(crop=c[0],growth_stage=stage,stage_duration_days=end-start,starting_day=start,ending_day=end,water_requirement_mm=round(c[7]*fraction,1),nutrient_requirements='Stage-adjusted NPK; confirm with soil test.',care_instructions=['Ensure healthy establishment and gap filling.','Monitor weeds and maintain soil moisture.','Scout for pests and support flowering/fruit set.','Harvest at crop-specific maturity and dry/store safely.'][stage_i],data_type=DATA_TYPE))
    save('irrigation_data.csv',irrig); save('fertilizer_data.csv',fert); save('growth_stages.csv',growth)
    diseases=[]; pests=[]
    diseaseset=[('blast','Fungal'),('leaf spot','Fungal'),('rust','Fungal'),('blight','Bacterial'),('mosaic','Viral'),('wilt','Fungal'),('powdery mildew','Fungal'),('root rot','Fungal'),('leaf curl','Viral'),('anthracnose','Fungal'),('downy mildew','Fungal'),('bacterial streak','Bacterial'),('smut','Fungal'),('scab','Fungal'),('canker','Bacterial'),('dieback','Fungal'),('damping off','Fungal')]
    for i in range(510):
        crop=names[i%len(names)]; d,ca=diseaseset[(i//len(names))%len(diseaseset)]; diseases.append(dict(disease_id=f'D{i:04}',crop=crop,disease=f'{crop} {d}',symptoms='Discoloration, lesions or reduced vigour; confirm against local diagnostic guidance.',causes=f'{ca} pathogen favoured by susceptible host and conducive conditions.',visible_signs='Visible lesions or abnormal tissue; signs vary with crop and stage.',prevention='Use clean seed, resistant varieties, sanitation and balanced nutrition.',treatment='Remove affected material where appropriate; consult extension service for registered controls.',severity=['Low','Moderate','High'][i%3],data_type=DATA_TYPE))
    for i in range(120): pests.append(dict(pest_id=f'PE{i:03}',crop=names[i%len(names)],pest=['Aphid','Stem borer','Whitefly','Fruit borer','Thrips','Armyworm'][i%6],pest_category=['Insect','Insect','Insect','Insect','Insect','Insect'][i%6],symptoms='Feeding damage, wilting or honeydew; inspect crop regularly.',damage='Can reduce plant vigour and marketable yield.',preventive_measures='Field sanitation, monitoring, crop rotation and habitat management.',integrated_pest_management='Use economic thresholds, biological control and locally approved selective controls.',data_type=DATA_TYPE))
    save('disease_information.csv',diseases); save('pest_information.csv',pests)
    markets=[]
    for i in range(18000):
        l=locs[i%len(locs)]; c=CROPS[(i*5)%len(CROPS)]; month=i%12+1; seasonal=1+0.10*np.sin(month*np.pi/6); price=max(500,float(RNG.normal(2300,550))*seasonal*(1.2 if c[1] in ('Spice','Fruit') else 1)); markets.append(dict(market_id=f'M{i:05}',state=l['state'],district=l['district'],crop=c[0],market_name=f'{l["district"]} APMC',month=month,year=2024-(i//(len(locs)*12))%3,price_per_quintal_inr=round(price,2),data_type=DATA_TYPE))
    save('market_prices.csv',markets)
    econ=[]
    for i in range(3000):
        c=CROPS[i%len(CROPS)]; area=round(float(RNG.uniform(.5,10)),3); y=round(float(RNG.uniform(c[10],c[11])),3); production=round(area*y,3); price=round(float(RNG.uniform(1300,5000)),2); seed=round(area*float(RNG.uniform(1200,4500)),2); fertilizer=round(area*float(RNG.uniform(2500,8500)),2); irrigation=round(area*float(RNG.uniform(900,5000)),2); labour=round(area*float(RNG.uniform(6000,18000)),2); other=round(area*float(RNG.uniform(1500,6000)),2); total=round(seed+fertilizer+irrigation+labour+other,2); revenue=round(production*10*price,2)
        econ.append(dict(economics_id=f'E{i:04}',crop=c[0],cultivated_area_ha=area,estimated_production_t=production,selling_price_inr_quintal=price,seed_expenses_inr=seed,fertilizer_expenses_inr=fertilizer,irrigation_expenses_inr=irrigation,labour_expenses_inr=labour,other_expenses_inr=other,total_expenses_inr=total,revenue_inr=revenue,estimated_profit_loss_inr=round(revenue-total,2),data_type=DATA_TYPE))
    save('farm_economics.csv',econ)
    print(f'Generated 13 CSV datasets in {OUT}')
if __name__=='__main__': main()
