    fill("delta",saved===0 ? "两种方案的读取量相同。" :
        "阶段复用的读取量"+(saved>0?"减少 ":"增加 ")+mib(Math.abs(saved))+" MiB。");
    fill("explain","预计输出 "+plan.lo+"–"+plan.hi+" 个词元时，固定分区把输入拆成 "
         +plan.parts.length+" 批。阶段复用始终为一批，读取量比容量下界多 "
         +(plan.next-plan.lower).toLocaleString("en-US")+" B。");
