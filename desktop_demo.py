"""Local demonstration UI. No server, public upload, or fake protection fallback."""
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

ROOT=Path(__file__).resolve().parent
app=tk.Tk(); app.title('A105 语音隐私保护 · 本地演示'); app.geometry('720x360')
audio=tk.StringVar(); checkpoint=tk.StringVar(); status=tk.StringVar(value='请先完成训练，再选择真实生成的 patch.pt。')

def choose(var,types):
    name=filedialog.askopenfilename(filetypes=types)
    if name: var.set(name)

for row,(label,var,types) in enumerate([
    ('输入音频',audio,[('Audio','*.wav *.flac')]),
    ('训练扰动',checkpoint,[('PyTorch checkpoint','*.pt')])]):
    tk.Label(app,text=label).grid(row=row,column=0,padx=12,pady=16)
    tk.Entry(app,textvariable=var,width=65).grid(row=row,column=1)
    tk.Button(app,text='选择',command=lambda v=var,t=types:choose(v,t)).grid(row=row,column=2,padx=8)

def run():
    if not Path(audio.get()).is_file() or not Path(checkpoint.get()).is_file():
        messagebox.showerror('缺少输入','请选择音频和已训练扰动文件。'); return
    input_path=audio.get(); ckpt_path=checkpoint.get()
    button.config(state='disabled'); status.set('正在处理……')
    def worker():
        try:
            result=subprocess.run([sys.executable,str(ROOT/'pipeline.py'),'protect','--input',input_path,
                '--checkpoint',ckpt_path,'--output',str(ROOT/'runs/demo')],cwd=ROOT,capture_output=True,text=True)
            message='处理完成：runs/demo/protected.wav\n这不代表保护有效，需另行运行识别评估。' if result.returncode==0 else '处理失败：'+result.stderr[-900:]
        except Exception as e: message=str(e)
        app.after(0,lambda:finish(message))
    threading.Thread(target=worker,daemon=True).start()

def finish(message): status.set(message); button.config(state='normal')

button=tk.Button(app,text='生成保护音频',command=run); button.grid(row=2,column=1,pady=10)
tk.Label(app,textvariable=status,wraplength=650,justify='left').grid(row=3,column=0,columnspan=3,padx=20,pady=16)
tk.Label(app,text='本地原型；尚未接课程指定前端，也不代表华为云部署完成。',fg='#555555').grid(row=4,column=0,columnspan=3)
app.mainloop()
