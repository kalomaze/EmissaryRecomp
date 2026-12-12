cd /e/brawl-online-testing/locals/scene
B=../blender-4.5.17-windows-x64/blender.exe
export VIEW=AgX LOOK="AgX - Medium High Contrast"
$B -b -P scene.py -- uv "E:/brawl-online-testing/locals/scene/out/uv.png" 3200 1800 16 2>&1 | grep -E "Error|Traceback|rendered"
VIEW=Standard LOOK= $B -b -P scene.py -- screenlight "E:/brawl-online-testing/locals/scene/out/screenlight.png" 1600 900 256 2>&1 | grep -E "Error|Traceback|rendered"
$B -b -P scene.py -- base "E:/brawl-online-testing/locals/scene/out/base.png" 3200 1800 512 2>&1 | grep -E "Error|Traceback|rendered"
python -I make_assets.py
echo ALL-DONE
