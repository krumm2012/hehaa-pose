function trainingTime(s){return s.recorded_at||s.timestamp||0;}
function timeBasis(s){return ({osd:"OSD",osd_inferred:"OSD 回推",analysis:"分析时间"})[s.time_basis]||"";}
function sessionLabel(s){
  const local=trainingTime(s)?new Date(trainingTime(s)*1000).toLocaleString("zh-CN",{hour12:false,timeZone:"Asia/Shanghai"}):s.display_time;
  const file=s.source_name||"";
  const readable=file&&!file.includes("://")&&!/^[\da-f]{32}\./i.test(file);
  const status={failed:"失败 · 不计入",pending:"未完成 · 不计入",invalid:"清单异常 · 不计入"}[s.training_status]
    || {deferred:"索引待同步",unavailable:"等待分析文件"}[s.index_status];
  return [local,timeBasis(s),status,s.player_name||"未绑定学员",s.event_count+" 拍",readable?file:""].filter(Boolean).join(" · ");
}
