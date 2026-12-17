<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0"
    xmlns:xsl="http://www.w3.org/1999/XSL/Transform"
    xmlns:tei="http://www.tei-c.org/ns/1.0"
    exclude-result-prefixes="tei">

    <xsl:output method="text" encoding="UTF-8" indent="no"/>

    <!-- Template principal -->
    <xsl:template match="/">
        <xsl:apply-templates select="/descendant::tei:body/descendant::tei:p"/>
    </xsl:template>

    <!-- Traitement des paragraphes -->
    <xsl:template match="tei:p">
        <xsl:apply-templates select="node()"/>
        <xsl:text>&#xA;</xsl:text> <!-- Nouvelle ligne après chaque paragraphe -->
    </xsl:template>

    <!-- Traitement du texte normal -->

    <!-- Traitement des abréviations déjà développées -->
    <xsl:template match="tei:ex">
        <xsl:value-of select="."/>
    </xsl:template>

    <!-- Traitement des éléments hi (initiale et superscript) -->
    <xsl:template match="tei:hi">
        <xsl:value-of select="."/>
    </xsl:template>

    <!-- Traitement des sauts de ligne -->
    <xsl:template match="tei:lb">
        <xsl:if test="@break='yes'">
            <xsl:text>&#xA;</xsl:text>
        </xsl:if>
    </xsl:template>



    <!-- Traitement des colonnes -->
    <xsl:template match="tei:foreign | tei:teiHeader | tei:cb | tei:pb | tei:lb |tei:cb | tei:note"></xsl:template>


</xsl:stylesheet>