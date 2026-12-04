window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    packages: {'[+]': ['boldsymbol', 'upgreek']},
    macros: {
      bm: ["{\\boldsymbol{#1}}", 1],
      argmax: ["{\\operatorname{arg max}}"],
      maximize: ["{\\operatorname{maximize}}"],
      subjectto: ["{\\operatorname{subject to}}"],
    }
  },
  loader: {
    load: ['[tex]/boldsymbol', '[tex]/upgreek']
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  },
  output: {
    font: 'mathjax-newcm'
  }
};

document$.subscribe(() => { 
  MathJax.startup.output.clearCache()
  MathJax.typesetClear()
  MathJax.texReset()
  MathJax.typesetPromise()
})
