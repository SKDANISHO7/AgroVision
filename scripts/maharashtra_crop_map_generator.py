import json
from html import escape
from pathlib import Path

# Data for 36 districts of Maharashtra
DATA = [
    ['Mumbai City', 'Konkan', 18.93, 72.82],
    ['Mumbai Suburban', 'Konkan', 19.076, 72.8777],
    ['Thane', 'Konkan', 19.2183, 72.9781],
    ['Palghar', 'Konkan', 19.6936, 72.7655],
    ['Raigad', 'Konkan', 18.5158, 73.1718],
    ['Ratnagiri', 'Konkan', 16.9944, 73.3],
    ['Sindhudurg', 'Konkan', 16.1158, 73.5594],
    ['Pune', 'Pune', 18.5204, 73.8567],
    ['Satara', 'Pune', 17.6805, 73.9911],
    ['Solapur', 'Pune', 17.6599, 75.9064],
    ['Kolhapur', 'Pune', 16.705, 74.2433],
    ['Sangli', 'Pune', 16.8524, 74.5815],
    ['Nashik', 'Nashik', 19.9975, 73.7898],
    ['Dhule', 'Nashik', 20.9042, 74.7749],
    ['Nandurbar', 'Nashik', 21.7469, 74.124],
    ['Jalgaon', 'Nashik', 21.0077, 75.5626],
    ['Ahilyanagar', 'Nashik', 19.0948, 74.748],
    ['Chhatrapati Sambhajinagar', 'Chhatrapati Sambhajinagar', 19.8762, 75.3433],
    ['Jalna', 'Chhatrapati Sambhajinagar', 19.841, 75.8864],
    ['Beed', 'Chhatrapati Sambhajinagar', 18.9891, 75.7601],
    ['Parbhani', 'Chhatrapati Sambhajinagar', 19.2684, 76.7748],
    ['Hingoli', 'Chhatrapati Sambhajinagar', 19.5781, 77.0988],
    ['Nanded', 'Chhatrapati Sambhajinagar', 19.1628, 77.3171],
    ['Latur', 'Chhatrapati Sambhajinagar', 18.4088, 76.5604],
    ['Dharashiv', 'Chhatrapati Sambhajinagar', 18.1861, 76.0419],
    ['Amravati', 'Amravati', 20.9374, 77.7796],
    ['Akola', 'Amravati', 20.7002, 77.0082],
    ['Buldhana', 'Amravati', 20.5293, 76.1837],
    ['Yavatmal', 'Amravati', 20.3888, 78.1348],
    ['Washim', 'Amravati', 20.1005, 77.1351],
    ['Nagpur', 'Nagpur', 21.1458, 79.0882],
    ['Bhandara', 'Nagpur', 21.1718, 79.652],
    ['Gondia', 'Nagpur', 21.4598, 80.2244],
    ['Wardha', 'Nagpur', 20.7453, 78.6022],
    ['Chandrapur', 'Nagpur', 19.9615, 79.2961],
    ['Gadchiroli', 'Nagpur', 20.1837, 80.0]
]


def build_map():
    print("Building Map components...")
    try:
        import folium
        from folium.plugins import MarkerCluster
    except ImportError:
        raise SystemExit(
            "Folium is required to regenerate the map. Install project requirements first.")

    root = Path(__file__).resolve().parents[1]
    apy_path = root / "data" / "real" / "districtwise_apy_2024_25.json"
    with apy_path.open(encoding="utf-8") as source_file:
        apy_data = json.load(source_file)

    aliases = {"Chhatrapati Sambhajinagar": "Chh.Sambhajinagar"}

    def number(value, digits=2):
        return "-" if value is None else f"{value:,.{digits}f}"

    def district_popup(row):
        district, division, lat, lon = row
        source_name = aliases.get(district, district)
        stats = apy_data["districts"].get(source_name)
        title = escape(district)
        if not stats:
            return f"""
            <div class="district-card"><h2>{title}</h2>
            <p>No district-level crop estimate for this district appears in the source report.</p>
            <small>Source: {escape(apy_data['source'])}, 2024-25.</small></div>
            """

        detailed = stats["detailed_crops"]
        active = [
            item for item in detailed
            if (item["production_00_tonnes"] or 0) > 0 and not item["crop"].startswith("Total ")
        ]
        chart_items = sorted(
            active, key=lambda item: item["production_00_tonnes"], reverse=True)[:8]
        max_production = max((item["production_00_tonnes"]
                             for item in chart_items), default=0) or 1
        bars = "".join(
            f'<div class="bar-row"><span>{escape(item["crop"])}</span>'
            f'<div class="bar-track"><i style="width:{100 * item["production_00_tonnes"] / max_production:.1f}%"></i></div>'
            f'<b>{number(item["production_00_tonnes"])}</b></div>'
            for item in chart_items
        ) or '<p>No crop production is recorded for this district.</p>'

        summary_names = {"Total Foodgrains", "Total Cereals",
                         "Total Pulses", "Total Oilseeds"}
        summaries = [item for item in stats["summary_totals"]
                     if item["crop"] in summary_names]
        summary_table = "".join(
            f'<tr><th>{escape(item["crop"])}</th><td>{number(item["area_00_ha"])}</td>'
            f'<td>{number(item["production_00_tonnes"])}</td><td>{number(item["productivity_kg_ha"])}</td></tr>'
            for item in summaries
        )

        def table_rows(items):
            return "".join(
                f'<tr><td>{escape(item["crop"])}</td><td>{number(item["area_00_ha"])}</td>'
                f'<td>{number(item["production_00_tonnes"])}</td><td>{number(item["productivity_kg_ha"])}</td></tr>'
                for item in items
            )

        return f"""
        <div class="district-card">
          <h2>{title}</h2><p class="subhead">{escape(division)} Division · APY estimates, 2024-25</p>
          <h3>Highest production crop groups</h3><div class="chart">{bars}</div>
          <p class="units">Production values are in 00 tonnes (100 tonnes).</p>
          <h3>Season totals</h3>
          <div class="table-wrap"><table><thead><tr><th>Crop group</th><th>Area (00 ha)</th><th>Production (00 tonnes)</th><th>Yield (kg/ha)</th></tr></thead>
          <tbody>{summary_table}</tbody></table></div>
          <details><summary>All 54 seasonal crop records</summary>
            <div class="table-wrap"><table><thead><tr><th>Crop</th><th>Area (00 ha)</th><th>Production (00 tonnes)</th><th>Productivity (kg/ha)</th></tr></thead>
            <tbody>{table_rows(detailed)}</tbody></table></div>
          </details>
          <details><summary>All 18 crop total records</summary>
            <div class="table-wrap"><table><thead><tr><th>Crop total</th><th>Area (00 ha)</th><th>Production (00 tonnes)</th><th>Productivity (kg/ha)</th></tr></thead>
            <tbody>{table_rows(stats["summary_totals"])}</tbody></table></div>
          </details>
          <p class="source">Source: {escape(apy_data['source'])}; Final Advance Estimates of Area, Production &amp; Productivity of Principal Crops during 2024-25 in Maharashtra.</p>
        </div>
        """

    # Centered near the geographical midpoint of Maharashtra
    m = folium.Map(location=[19.7515, 75.7139], zoom_start=7,
                   control_scale=True, zoom_control=False)
    m.fit_bounds([[16.0, 72.5], [22.1, 80.7]], padding=(18, 18))

    marker_cluster = MarkerCluster().add_to(m)
    marker_ui_data = []

    css = """
    <style>
      body{margin:0;padding:16px;font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:#1e3028;background:#fff}
      .district-card{max-width:740px}.district-card h2{margin:0;color:#145c3c;font-size:22px;letter-spacing:-.02em}
      .subhead,.units,.source{color:#66766e;font-size:12px}.district-card h3{margin:18px 0 8px;font-size:14px}
      .bar-row{display:grid;grid-template-columns:minmax(110px,160px) 1fr 72px;gap:10px;align-items:center;margin:8px 0;font-size:12px}
      .bar-row>span{overflow-wrap:anywhere}.bar-track{height:11px;background:#e8efe9;border-radius:10px;overflow:hidden}
      .bar-track i{display:block;height:100%;background:linear-gradient(90deg,#54b981,#14804e);border-radius:10px}
      .table-wrap{max-height:230px;overflow:auto;border:1px solid #dce5dd;border-radius:10px}
      table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:right;padding:8px 9px;border-bottom:1px solid #e9efea;white-space:nowrap}
      th:first-child,td:first-child{text-align:left}thead th{position:sticky;top:0;background:#f3f7f4;color:#43564a}
      tbody tr:nth-child(even){background:#fafcfb}details{margin-top:12px;padding:10px 12px;border:1px solid #e1e9e3;border-radius:10px}
      summary{cursor:pointer;color:#176b43;font-weight:650}.units{margin:8px 0;color:#738078}
      @media(max-width:540px){body{padding:12px}.bar-row{grid-template-columns:105px 1fr 60px;gap:6px}th,td{padding:7px 6px}}
    </style>
    """

    for row in DATA:
        html = css + district_popup(row)
        iframe = folium.IFrame(html=html, width=700, height=520)
        popup = folium.Popup(iframe, max_width=740, max_height=560)

        # Color coordinate markers by Administrative Division
        div_colors = {
            "Konkan": "blue",
            "Pune": "green",
            "Nashik": "purple",
            "Chhatrapati Sambhajinagar": "orange",
            "Amravati": "darkred",
            "Nagpur": "red"
        }
        color = div_colors.get(row[1], "cadetblue")

        marker = folium.Marker(
            location=[row[2], row[3]],
            popup=popup,
            tooltip=f"{row[0]} · open district report",
            icon=folium.Icon(color=color, icon="leaf")
        )
        marker.add_to(marker_cluster)

        source_name = aliases.get(row[0], row[0])
        stats = apy_data["districts"].get(source_name)
        active_crops = []
        if stats:
            active_crops = sorted({
                item["crop"] for item in stats["detailed_crops"]
                if not item["crop"].startswith("Total ")
                and ((item["area_00_ha"] or 0) > 0 or (item["production_00_tonnes"] or 0) > 0)
            })
        marker_ui_data.append({
            "name": row[0],
            "division": row[1],
            "has_report": bool(stats),
            "crops": active_crops,
            "marker": marker.get_name(),
        })

    divisions = sorted({row[1] for row in DATA})
    crop_names = sorted(
        {crop for item in marker_ui_data for crop in item["crops"]})
    divisions_options = ''.join(
        f'<option value="{escape(d)}">{escape(d)}</option>' for d in divisions)
    crop_options = ''.join(
        f'<option value="{escape(c)}">{escape(c)}</option>' for c in crop_names)

    controls = f"""
    <aside id="district-panel" aria-label="Maharashtra crop map controls">
      <div class="panel-topline">
        <div class="brand-mark" aria-hidden="true">🌿</div>
        <div class="brand-copy"><div class="eyebrow">AGROVISION · MAHARASHTRA</div><h1>Crop intelligence</h1></div>
        <button id="panel-toggle" class="icon-button" type="button" aria-label="Collapse district panel" title="Collapse panel">⌃</button>
      </div>
      <p class="panel-intro">Explore crop estimates district by district.</p>
      <div class="report-stats"><span class="stat-number">34</span><span>district reports</span><span class="stat-divider"></span><span>2024–25</span></div>
      <label class="field-label" for="district-search">Find a district</label>
      <div class="search-wrap"><span aria-hidden="true">⌕</span><input id="district-search" type="search" placeholder="Search by district name" autocomplete="off"><button id="clear-search" type="button" aria-label="Clear search">×</button></div>
      <div class="filter-grid">
        <label><span class="field-label">Division</span><select id="division-filter"><option value="">All divisions</option>{divisions_options}</select></label>
        <label><span class="field-label">Crop group</span><select id="crop-filter"><option value="">All crop groups</option>{crop_options}</select></label>
      </div>
      <div class="results-heading"><span id="result-count">36 districts</span><button id="reset-filters" type="button">Reset filters</button></div>
      <div id="district-list" role="listbox" aria-label="Districts"></div>
      <div class="panel-bottom"><span class="legend-dot"></span> Crop report available <span class="legend-missing">• 2 districts have no PDF data</span></div>
      <button id="overview-button" class="overview-button" type="button"><span>⌖</span> Show all Maharashtra</button>
    </aside>
    <button id="panel-reopen" type="button" aria-label="Open map controls">☰ <span>Districts</span></button>
    <div id="map-hint"><span>↖</span> Select a marker or district to open its report</div>
    """

    panel_css = """
    <style>
      :root{--forest:#155c3d;--leaf:#258653;--ink:#1e3028;--muted:#718078;--line:#e2eae4;--soft:#f5f8f5}
      #district-panel{position:fixed;z-index:1000;top:16px;left:16px;width:338px;max-height:calc(100vh - 32px);display:flex;flex-direction:column;box-sizing:border-box;padding:18px;background:rgba(255,255,255,.97);border:1px solid rgba(216,228,218,.95);border-radius:20px;box-shadow:0 14px 45px rgba(19,49,32,.18);font:13px/1.4 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);backdrop-filter:blur(12px)}
      .panel-topline{display:flex;align-items:center;gap:11px}.brand-mark{display:grid;place-items:center;width:40px;height:40px;border-radius:13px;background:#eaf5ed;font-size:21px}.brand-copy{flex:1}.eyebrow{font-size:9px;font-weight:800;letter-spacing:.12em;color:var(--leaf)}
      .brand-copy h1{margin:2px 0 0;font-size:19px;line-height:1.1;letter-spacing:-.04em}.icon-button{width:30px;height:30px;border:0;border-radius:9px;background:var(--soft);color:var(--forest);cursor:pointer;font-size:17px}
      .panel-intro{margin:13px 0 12px;color:var(--muted);font-size:12px}.report-stats{display:flex;align-items:center;gap:8px;padding:10px 12px;margin-bottom:14px;border:1px solid #e4eee6;background:#f5faf6;border-radius:12px;color:#607168;font-size:11px}.stat-number{font-size:20px;font-weight:800;color:var(--forest)}.stat-divider{height:18px;border-left:1px solid #d6e3d9;margin:0 2px 0 auto}
      .field-label{display:block;margin:0 0 6px;color:#506158;font-size:11px;font-weight:700}.search-wrap{height:40px;display:flex;align-items:center;gap:9px;padding:0 11px;border:1px solid #dbe5dd;border-radius:11px;background:#fff;color:#7c8981}.search-wrap:focus-within{border-color:#64a87d;box-shadow:0 0 0 3px rgba(64,147,92,.12)}.search-wrap>span{font-size:22px;line-height:1}.search-wrap input{width:100%;min-width:0;border:0;outline:0;font:inherit;color:var(--ink);background:transparent}.search-wrap input::placeholder{color:#a0aaa3}.search-wrap button{border:0;background:none;color:#87948b;font-size:20px;cursor:pointer}
      .filter-grid{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin-top:13px}.filter-grid select{width:100%;height:37px;padding:0 8px;border:1px solid #dbe5dd;border-radius:10px;background:#fff;color:#304238;font:inherit;outline:none}.filter-grid select:focus{border-color:#64a87d}
      .results-heading{display:flex;justify-content:space-between;align-items:center;margin:17px 1px 7px;font-size:11px;font-weight:750;color:#4d6055}.results-heading button{border:0;background:none;color:var(--leaf);font:inherit;cursor:pointer}.results-heading button:hover{text-decoration:underline}
      #district-list{overflow:auto;min-height:50px;overscroll-behavior:contain;padding-right:3px}#district-list::-webkit-scrollbar{width:5px}#district-list::-webkit-scrollbar-thumb{background:#d6e2d9;border-radius:5px}
      .district-result{width:100%;display:flex;align-items:center;gap:10px;padding:9px 8px;border:0;border-bottom:1px solid #f0f3f0;background:transparent;text-align:left;cursor:pointer;border-radius:9px;color:var(--ink)}.district-result:hover,.district-result:focus-visible{outline:0;background:#f2f8f3}.district-result .result-pin{width:28px;height:28px;display:grid;place-items:center;flex:0 0 auto;background:#edf5ef;border-radius:9px;color:var(--leaf);font-size:12px}.result-text{flex:1;min-width:0}.result-name{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:700;font-size:12px}.result-division{display:block;margin-top:2px;color:#89958d;font-size:10px}.result-arrow{color:#94a198}.no-results{padding:18px 8px;color:var(--muted);text-align:center}
      .panel-bottom{padding-top:12px;margin-top:8px;border-top:1px solid var(--line);color:#596a60;font-size:10px}.legend-dot{display:inline-block;width:7px;height:7px;margin-right:4px;border-radius:50%;background:#29915c}.legend-missing{color:#8d9891}
      .overview-button{display:flex;justify-content:center;align-items:center;gap:8px;height:40px;margin-top:12px;border:0;border-radius:11px;background:var(--forest);color:#fff;font:inherit;font-size:12px;font-weight:700;cursor:pointer;box-shadow:0 4px 10px rgba(21,92,61,.16)}.overview-button:hover{background:#0e4a30}.overview-button span{font-size:18px}
      #panel-reopen{display:none;position:fixed;z-index:1001;top:16px;left:16px;height:42px;padding:0 14px;border:1px solid var(--line);border-radius:13px;background:#fff;box-shadow:0 6px 22px rgba(19,49,32,.16);color:var(--forest);font-weight:750;cursor:pointer}#panel-reopen span{margin-left:5px}
      #map-hint{position:fixed;z-index:500;right:16px;bottom:18px;padding:9px 13px;border:1px solid rgba(221,231,223,.9);border-radius:11px;background:rgba(255,255,255,.94);box-shadow:0 4px 16px rgba(28,49,34,.1);color:#64736a;font:11px Inter,ui-sans-serif,system-ui,sans-serif}#map-hint span{margin-right:5px;color:var(--leaf)}
      .leaflet-container{background:#e8efe9}.leaflet-control-zoom a{color:#1c5f40!important}
      @media(max-width:600px){ #district-panel{top:8px;left:8px;width:calc(100vw - 16px);max-height:54vh;padding:13px;border-radius:16px}.panel-intro{margin:8px 0}.report-stats{margin-bottom:9px;padding:7px 10px}.filter-grid{margin-top:9px}.results-heading{margin-top:10px}#district-list{min-height:28px}.district-result{padding:7px}.panel-bottom{padding-top:8px;margin-top:5px}.overview-button{height:36px;margin-top:8px}#panel-reopen{top:8px;left:8px}#map-hint{right:8px;bottom:8px;font-size:10px}.leaflet-popup-content{margin:8px!important}.leaflet-popup-content-wrapper{border-radius:14px!important}}
    </style>
    """

    map_var = m.get_name()
    cluster_var = marker_cluster.get_name()
    ui_script = f"""
    setTimeout(() => {{
    L.control.zoom({{position:'topright'}}).addTo({map_var});
    const districtData = {json.dumps(marker_ui_data, ensure_ascii=False)};
    const mapInstance = {map_var};
    const markerGroup = {cluster_var};
    const searchBox = document.getElementById('district-search');
    const divisionBox = document.getElementById('division-filter');
    const cropBox = document.getElementById('crop-filter');
    const listBox = document.getElementById('district-list');
    const panel = document.getElementById('district-panel');
    const allMarkers = districtData.map(item => item.marker);

    function renderDistricts() {{
      const query = searchBox.value.trim().toLocaleLowerCase();
      const division = divisionBox.value;
      const crop = cropBox.value;
      const visible = districtData.filter(item =>
        item.name.toLocaleLowerCase().includes(query) &&
        (!division || item.division === division) &&
        (!crop || item.crops.includes(crop))
      );
      const visibleMarkers = new Set(visible.map(item => item.marker));
      districtData.forEach(item => {{
        const marker = window[item.marker];
        if (visibleMarkers.has(item.marker) && !markerGroup.hasLayer(marker)) markerGroup.addLayer(marker);
        if (!visibleMarkers.has(item.marker) && markerGroup.hasLayer(marker)) markerGroup.removeLayer(marker);
      }});
      document.getElementById('result-count').textContent = `${{visible.length}} district${{visible.length === 1 ? '' : 's'}}`;
      listBox.innerHTML = visible.length ? visible.map((item, index) => `
        <button type="button" class="district-result" role="option" data-index="${{districtData.indexOf(item)}}" aria-label="Open ${{item.name}} district report">
          <span class="result-pin">${{item.has_report ? '●' : '○'}}</span>
          <span class="result-text"><span class="result-name">${{item.name}}</span><span class="result-division">${{item.division}} Division · ${{item.has_report ? 'APY report' : 'No PDF data'}}</span></span>
          <span class="result-arrow">›</span>
        </button>`).join('') : '<div class="no-results">No districts match these filters.</div>';
      listBox.querySelectorAll('.district-result').forEach(button => button.addEventListener('click', () => focusDistrict(Number(button.dataset.index))));
    }}

    function focusDistrict(index) {{
      const item = districtData[index];
      const marker = window[item.marker];
      const open = () => {{ marker.openPopup(); mapInstance.panBy([-150, 0], {{animate:true}}); }};
      if (markerGroup.hasLayer(marker)) markerGroup.zoomToShowLayer(marker, open);
    }}

    searchBox.addEventListener('input', renderDistricts);
    divisionBox.addEventListener('change', renderDistricts);
    cropBox.addEventListener('change', renderDistricts);
    document.getElementById('clear-search').addEventListener('click', () => {{ searchBox.value = ''; searchBox.focus(); renderDistricts(); }});
    document.getElementById('reset-filters').addEventListener('click', () => {{ searchBox.value = ''; divisionBox.value = ''; cropBox.value = ''; renderDistricts(); }});
    document.getElementById('overview-button').addEventListener('click', () => {{
      searchBox.value = ''; divisionBox.value = ''; cropBox.value = ''; renderDistricts();
      mapInstance.fitBounds(allMarkers.map(name => window[name].getLatLng()), {{padding:[28,28]}});
    }});
    document.getElementById('panel-toggle').addEventListener('click', () => {{ panel.style.display = 'none'; document.getElementById('panel-reopen').style.display = 'block'; }});
    document.getElementById('panel-reopen').addEventListener('click', () => {{ panel.style.display = 'flex'; document.getElementById('panel-reopen').style.display = 'none'; }});
    document.addEventListener('keydown', event => {{
      if (event.key === '/' && !['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) {{ event.preventDefault(); searchBox.focus(); }}
      if (event.key === 'Escape' && document.activeElement === searchBox) {{ searchBox.value = ''; renderDistricts(); searchBox.blur(); }}
    }});
    renderDistricts();
    }}, 0);
    """
    m.get_root().html.add_child(folium.Element(controls + panel_css))
    m.get_root().script.add_child(folium.Element(ui_script))

    output_path = root / "frontend" / "maharashtra_crop_map.html"
    m.save(str(output_path))
    print(f"Map build finished: {output_path}")


if __name__ == "__main__":
    build_map()
