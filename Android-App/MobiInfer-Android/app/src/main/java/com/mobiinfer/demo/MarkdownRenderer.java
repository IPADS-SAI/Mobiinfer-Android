package com.mobiinfer.demo;

import android.content.Context;
import android.content.res.Configuration;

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

    /** Full Markdown renderer with native table formatting for completed messages. */
    public static Markwon create(Context context) {
        float density = context.getResources().getDisplayMetrics().density;
        int cellPadding = Math.round(4f * density);
        int borderWidth = Math.max(1, Math.round(density));
        TableTheme tableTheme = TableTheme.buildWithDefaults(context)
                .tableCellPadding(cellPadding)
                .tableBorderWidth(borderWidth)
                .build();
        return Markwon.builder(context)
                .usePlugin(TablePlugin.create(tableTheme))
                .usePlugin(syntaxPlugin(context))
                .build();
    }

    /**
     * Lightweight renderer for live token streaming (omits TablePlugin so
     * Markwon's async TableRowSpan/TableRowsScheduler never causes 15 FPS
     * collapse/expand layout twitching while rows are still arriving).
     */
    public static Markwon createStreaming(Context context) {
        return Markwon.builder(context)
                .usePlugin(syntaxPlugin(context))
                .build();
    }
}
