package com.mobiinfer.demo;

import android.content.Context;
import android.content.res.Configuration;

import com.mobiinfer.demo.math.MarkdownMathPlugin;

import io.noties.markwon.Markwon;
import io.noties.markwon.ext.tables.TablePlugin;
import io.noties.markwon.ext.tables.TableTheme;
import io.noties.markwon.syntax.Prism4jTheme;
import io.noties.markwon.syntax.Prism4jThemeDarkula;
import io.noties.markwon.syntax.Prism4jThemeDefault;
import io.noties.markwon.syntax.SyntaxHighlightPlugin;
import io.noties.prism4j.Prism4j;
import io.noties.prism4j.annotations.PrismBundle;

// Bundle only Python; other code blocks retain ordinary Markdown formatting.
@PrismBundle(include = {"python"}, grammarLocatorClassName = ".PythonGrammarLocator")
public final class MarkdownRenderer {
    private MarkdownRenderer() {}

    private static SyntaxHighlightPlugin syntaxPlugin(Context context) {
        boolean dark = (context.getResources().getConfiguration().uiMode
                & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
        Prism4jTheme theme = dark ? Prism4jThemeDarkula.create() : Prism4jThemeDefault.create();
        return SyntaxHighlightPlugin.create(new Prism4j(new PythonGrammarLocator()), theme);
    }

    /** Full Markdown renderer with native table formatting for completed messages and committed table rows. */
    public static Markwon create(Context context) {
        float density = context.getResources().getDisplayMetrics().density;
        int cellPadding = Math.round(4f * density);
        int borderWidth = Math.max(1, Math.round(density));
        TableTheme tableTheme = TableTheme.buildWithDefaults(context)
                .tableCellPadding(cellPadding)
                .tableBorderWidth(borderWidth)
                .build();
        return Markwon.builder(context)
                .usePlugin(MarkdownMathPlugin.create())
                .usePlugin(TablePlugin.create(tableTheme))
                .usePlugin(syntaxPlugin(context))
                .build();
    }

    /**
     * Streaming Markdown renderer without TablePlugin so non-table content and
     * incomplete table headers render rich Markdown/math/code live without
     * mid-line table layout churn; committed table rows switch to [create].
     */
    public static Markwon createStreaming(Context context) {
        return Markwon.builder(context)
                .usePlugin(MarkdownMathPlugin.create())
                .usePlugin(syntaxPlugin(context))
                .build();
    }
}
