import os
import runpy

# Set GDAL plugin path and dependent DLL folder for this process
os.environ.setdefault('GDAL_DRIVER_PATH', r'C:\Users\yolan_bosteels\AppData\Local\miniconda3\envs\geo\Library\lib\gdalplugins')
os.environ['PATH'] = r'C:\Users\yolan_bosteels\AppData\Local\miniconda3\envs\geo\Library\bin;' + os.environ.get('PATH', '')

# Run the target script in this process so it inherits the env settings
runpy.run_path('border_ai_vectorizer.py', run_name='__main__')
