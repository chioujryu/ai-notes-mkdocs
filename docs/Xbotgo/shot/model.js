// Channel order and dilation are shared by the architecture, plots and workbook.
export const dilations = [1, 2, 4, 8, 16, 1];
export const branches = [
  {id:'ball', title:'球', label:'球場位置', width:48, source:'YOLO26s + YOLO11s', keys:[10,24,31]},
  {id:'scene', title:'場景', label:'場景', width:768, source:'ConvNeXt-Tiny', keys:[0,1]},
  {id:'action', title:'動作', label:'連續動作', width:512, source:'R3D-18', keys:[0,1]},
  {id:'motion', title:'運動', label:'鏡頭與動作', width:51, source:'Motion', keys:[18,19]},
  {id:'audio', title:'聲音', label:'聲音', width:48, source:'Audio', keys:[0,1]}
];
let start=0;
for (const branch of branches) {
  branch.start=start;
  start+=branch.width;
}
