OutageCast demo (DS 340W Team 15, Neel Modi)

Open: double-click index.html (Chrome or Edge). Works offline, no server needed.

index.html      the page (HTML, CSS, JavaScript, map drawn with D3)
lib/            D3 7.9, topojson-client 3.1, U.S. county shapes (us-atlas 3.0.1)
data/           test-year forecasts and labels, made by build_data.py
build_data.py   python build_data.py <folder with demo_extract.npz> data <results/v2> <counties-albers-10m.json>
                demo_extract.npz comes from code/v2/demo/make_demo_extract.py, run on NCSA Delta
