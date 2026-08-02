// Google Earth Engine — export a 10 m Sentinel-2 B2/B3/B4 GeoTIFF for an AOI.
// Paste into https://code.earthengine.google.com
// 1) Draw a polygon and name it `aoi`.  2) Run.  3) Start the task in 'Tasks'.
// 4) Upload the downloaded .tif to the Forest Cover Mapping Platform.

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate('2025-04-01', '2025-05-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 1));

var img = s2.median().select(['B2', 'B3', 'B4']);   // band ORDER matters

Map.centerObject(aoi, 11);
Map.addLayer(img, {min: 0, max: 3000, bands: ['B4', 'B3', 'B2']}, 'S2 true colour');

Export.image.toDrive({
  image: img.toFloat(),        // reflectance DN — the app divides by 10000
  description: 'S2_RGB_AOI',
  region: aoi,
  scale: 10,                   // 10 m
  crs: 'EPSG:32631',           // metric/UTM CRS -> correct area computation
  maxPixels: 1e13
});
