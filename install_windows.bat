@echo off
echo Installing Enhanced Traffic Analysis System on Windows...
echo.

echo Step 1: Installing core packages...
pip install pandas numpy scikit-learn
if %errorlevel% neq 0 (
    echo Error installing core packages. Trying alternative approach...
    pip install --only-binary=all pandas numpy scikit-learn
)

echo.
echo Step 2: Installing scipy (Windows binary)...
pip install --only-binary=all scipy
if %errorlevel% neq 0 (
    echo Trying scipy-binary...
    pip install scipy-binary
)

echo.
echo Step 3: Installing web framework...
pip install flask flask-cors requests

echo.
echo Step 4: Installing data visualization...
pip install matplotlib seaborn plotly

echo.
echo Step 5: Installing geospatial packages...
pip install geopy

echo.
echo Step 6: Installing time series analysis...
pip install statsmodels

echo.
echo Step 7: Installing utilities...
pip install python-dotenv tqdm joblib

echo.
echo Step 8: Installing development tools...
pip install jupyter ipykernel

echo.
echo Step 9: Installing enhanced functionality...
pip install googlemaps polyline geocoder

echo.
echo Installation complete! Checking for any errors...
python -c "import pandas, numpy, scipy, sklearn, flask; print('Core packages imported successfully!')"

echo.
echo If you see any import errors above, please run the individual pip install commands manually.
echo.
pause
