    fill("delta",saved===0 ? "Both plans read the same number of bytes." :
        "Workspace reuse reads "+mib(Math.abs(saved))+(saved>0?" MiB less.":" MiB more."));
    const batches=plan.parts.length;
    fill("explain","For "+plan.lo+"–"+plan.hi+" output tokens, the static partition uses "
         +batches+(batches===1?" batch.":" batches.")+" Workspace reuse always uses one batch and reads "
         +(plan.next-plan.lower).toLocaleString("en-US")+" B above the capacity bound.");
